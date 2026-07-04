# 07 - 使用指南

> 本篇为「总」的第一部分，给出 Megatron-LM 的实战使用指南：从安装、快速冒烟测试，到 GPT/LLaMA/MoE/FSDP 训练，再到检查点转换、SLURM 启动、测试三层。阅读前置：[06-Data-Checkpoint.md](file:///workspace/ReadCode/06-Data-Checkpoint.md)。

## 一、概述

本指南面向**首次使用者**，目标是让读者在 30 分钟内跑通一个最小训练任务，并理解各典型训练场景的命令模板。所有命令均经过与仓库 [examples/](file:///workspace/examples) 对齐，但部分参数需根据本地硬件调整。

## 二、安装与环境

### 2.1 PyPI 安装（推荐快速上手）

```bash
uv pip install megatron-core
```

### 2.2 源码安装（开发/二次开发）

```bash
git clone https://github.com/NVIDIA/Megatron-LM.git
cd Megatron-LM
uv pip install -e .
# 显存不足时限制并行编译
MAX_JOBS=4 uv pip install -e .
```

> 详见 [docs/get-started/install.md](file:///workspace/docs/get-started/install.md) 与 [skills/mcore-build-and-dependency/SKILL.md](file:///workspace/skills/mcore-build-and-dependency/SKILL.md)（CI 容器 + uv 包管理）。

### 2.3 NGC 容器（生产推荐）

使用 NVIDIA NGC 的 `nvcr.io/nvidia/pytorch:YY.MM-py3` 容器，已预装 TE/NCCL/CUDA。版本由 [docker/.ngc_version.dev](file:///workspace/docker/.ngc_version.dev) 指定。

## 三、启动到训练的端到端流程

```mermaid
graph LR
    Install["安装  uv pip install  或  NGC 容器"]
    Data["数据预处理  preprocess_data.py  生成 IndexedDataset"]
    Tokenizer["准备 tokenizer  HF  SentencePiece  Tiktoken"]
    Launch["torchrun  启动 pretrain_gpt.py"]
    Init["initialize_megatron  建进程组  tokenizer"]
    Build["构建 model  optimizer  dataloader"]
    Loop["训练循环  forward  loss  backward  step"]
    Save["周期 save_checkpoint  async"]
    Eval["周期 evaluate"]

    Install --> Data
    Data --> Tokenizer
    Tokenizer --> Launch
    Launch --> Init
    Init --> Build
    Build --> Loop
    Loop --> Save
    Loop --> Eval

    style Install fill:#e3f2fd
    style Launch fill:#fff4e1
    style Loop fill:#fce4ec
```

> 图 1：启动到训练的端到端流程。安装 → 数据预处理（生成 IndexedDataset 的 `.bin`/`.idx`）→ 准备 tokenizer → torchrun 启动 → initialize_megatron → 构建 model/optimizer/dataloader → 训练循环（含周期 save 与 eval）。

## 四、快速开始：2-GPU 冒烟测试

[examples/run_simple_mcore_train_loop.py](file:///workspace/examples/run_simple_mcore_train_loop.py) 是最小冒烟测试，用 mock 数据训练一个 mini GPT，验证环境。

### 4.1 命令

```bash
# 在仓库根目录
torchrun --nproc_per_node=2 examples/run_simple_mcore_train_loop.py
```

### 4.2 关键代码解读

```python
# 1. 初始化 distributed + MPU
def initialize_distributed(tp_size=1, pp_size=1):
    parallel_state.destroy_model_parallel()
    torch.distributed.init_process_group(backend="nccl", ...)
    parallel_state.initialize_model_parallel(tp_size, pp_size)

# 2. 构建 model（用 local spec，不依赖 TE）
def model_provider() -> GPTModel:
    config = TransformerConfig(num_layers=8, hidden_size=128, ...)
    gpt_layer_spec = get_gpt_layer_local_spec(config)
    return GPTModel(config, ..., transformer_layer_spec=gpt_layer_spec)

# 3. 用 MockGPTDataset，无需真实数据
dataset = BlendedMegatronDatasetBuilder(...).build()

# 4. DDP wrap
model = DistributedDataParallel(config, model, ...)

# 5. 调度器（默认 1F1B）
forward_backward_func = get_forward_backward_func()

# 6. 训练循环
for iteration in range(args.train_iters):
    loss = forward_backward_func(forward_step, data_iterator, model, ...)
    finalize_model_grads(model, ...)
    optimizer.step()
```

### 4.3 预期结果

- 训练循环跑完不报错
- loss 从随机初始值缓慢下降（mock 数据，不期望收敛）
- 检查点写到指定路径

## 五、GPT 预训练：175B 示例

[examples/gpt3/train_gpt3_175b_distributed.sh](file:///workspace/examples/gpt3/train_gpt3_175b_distributed.sh) 是 GPT-3 175B 规模训练脚本。

### 5.1 命令模板

```bash
#!/bin/bash
GPUS_PER_NODE=8
NUM_NODES=1024  # 8192 GPU
WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))

DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE
    --nnodes $NUM_NODES
    --master_addr $MASTER_ADDR
    --master_port $MASTER_PORT
)

torchrun ${DISTRIBUTED_ARGS[@]} pretrain_gpt.py \
    --use-mcore-models \
    --tensor-model-parallel-size 8 \
    --pipeline-model-parallel-size 16 \
    --num-layers 96 \
    --hidden-size 12288 \
    --num-attention-heads 96 \
    --seq-length 2048 \
    --micro-batch-size 1 \
    --global-batch-size 1536 \
    --bf16 \
    --tokenizer-type GPT2BPETokenizer \
    --tokenizer-model /path/to/tokenizer.json \
    --data-path /path/to/data_{0..999}_text_document \
    --save /path/to/checkpoint \
    --load /path/to/checkpoint \
    --train-iters 500000
```

### 5.2 关键参数

| 参数 | 含义 |
|---|---|
| `--use-mcore-models` | 启用 mcore（而非 legacy）模型 |
| `--tensor-model-parallel-size` / `--pipeline-model-parallel-size` | TP/PP 大小 |
| `--num-layers` / `--hidden-size` / `--num-attention-heads` | 模型结构 |
| `--seq-length` / `--max-position-embeddings` | 序列长度 |
| `--micro-batch-size` / `--global-batch-size` | 批大小（micro 是单 GPU，global 是全局） |
| `--bf16` / `--fp16` / `--fp8` | 混合精度 |
| `--tokenizer-type` / `--tokenizer-model` | 分词器类型与路径 |
| `--data-path` | IndexedDataset 路径（支持 `{0..N}` 通配） |
| `--save` / `--load` | 检查点保存/加载路径 |
| `--train-iters` | 总训练迭代数 |

## 六、LLaMA-3 8B FP8 训练

[examples/llama/train_llama3_8b_h100_fp8.sh](file:///workspace/examples/llama/train_llama3_8b_h100_fp8.sh) 是 LLaMA-3 8B 在 H100 上用 FP8 训练的脚本。

### 6.1 关键参数

```bash
TP_SIZE=1
CP_SIZE=1
PP_SIZE=1
MICRO_BATCH_SIZE=1
GLOBAL_BATCH_SIZE=128
NUM_LAYERS=32
DTYPE="fp8"
SEQ_LENGTH=8192

torchrun ... pretrain_gpt.py \
    --use-mcore-models \
    --num-layers 32 \
    --hidden-size 4096 \
    --ffn-hidden-size 14336 \
    --num-attention-heads 32 \
    --seq-length 8192 \
    --fp8 \
    --tokenizer-type HFTokenizer \
    --tokenizer-model /path/to/llama3/tokenizer.json \
    ...
```

### 6.2 注意事项

- `CUDA_DEVICE_MAX_CONNECTIONS=1` 是 H100 FP8 性能关键环境变量（见 [skills/mcore-run-on-slurm/SKILL.md](file:///workspace/skills/mcore-run-on-slurm/SKILL.md)）
- FP8 需 TE 2.x+ 与 H100/Blackwell 硬件
- 8B 模型 TP=1 即可（单卡装得下），重点是 FP8 提速

## 七、MoE 训练：Mixtral 8x7B

[examples/mixtral/train_mixtral_8x7b_distributed.sh](file:///workspace/examples/mixtral/train_mixtral_8x7b_distributed.sh) 训练 Mixtral 8x7B MoE 模型。

### 7.1 MoE 专属参数

```bash
torchrun ... pretrain_gpt.py \
    --use-mcore-models \
    --num-experts 8 \
    --expert-model-parallel-size 4 \
    --moe-router-topk 2 \
    --moe-router-load-balancing-type aux_loss \
    --moe-aux-loss-coeff 1e-2 \
    --moe-token-dispatcher-type alltoall \
    --moe-grouped-gemm \
    ...
```

| 参数 | 含义 |
|---|---|
| `--num-experts` | 专家数 |
| `--expert-model-parallel-size` | EP 大小 |
| `--moe-router-topk` | 每 token 路由到几个专家 |
| `--moe-router-load-balancing-type` | 负载均衡策略（aux_loss/sinkhorn等） |
| `--moe-aux-loss-coeff` | aux loss 系数 |
| `--moe-token-dispatcher-type` | dispatcher 类型（alltoall/allgather） |
| `--moe-grouped-gemm` | 启用 grouped GEMM（TE 提供） |

## 八、megatron-FSDP 训练

[examples/megatron_fsdp/train_llama3_8b_fsdp_h100_fp8.sh](file:///workspace/examples/megatron_fsdp/train_llama3_8b_fsdp_h100_fp8.sh) 用 megatron-FSDP 训练 LLaMA-3 8B。

### 8.1 关键参数

```bash
torchrun ... pretrain_gpt.py \
    --use-mcore-models \
    --distributed-optimizer \
    --use-megatron-fsdp \
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 1 \
    --bf16 \
    ...
```

`--use-megatron-fsdp` 启用 megatron-FSDP（详见 [05-Optimizer-Distributed.md 第 10 节](file:///workspace/ReadCode/05-Optimizer-Distributed.md)）。适合 TP=PP=1 的场景，让 DP 维度承担参数分片。

## 九、检查点转换

### 9.1 Megatron ↔ HuggingFace

[tools/checkpoint/convert.py](file:///workspace/tools/checkpoint/convert.py) 是 CLI 入口：

```bash
# HF → Megatron (GPT)
python tools/checkpoint/convert.py \
    --loader hf_gpt_loader.py \
    --saver saver_core.py \
    --model-type GPT \
    --checkpoint-dir /path/to/hf/checkpoint \
    --output-dir /path/to/megatron/checkpoint \
    --target-tensor-parallel-size 8 \
    --target-pipeline-parallel-size 4

# Megatron → HF
python tools/checkpoint/convert.py \
    --loader loader_core.py \
    --saver hf_gpt_saver.py \
    --model-type GPT \
    --checkpoint-dir /path/to/megatron/checkpoint \
    --output-dir /path/to/hf/checkpoint
```

### 9.2 检查点格式转换矩阵

```mermaid
graph LR
    Mg["Megatron mcore"]
    MgLegacy["Megatron legacy"]
    HF["HuggingFace"]
    Mixtral["Mixtral HF"]
    Llava["LLaVA"]
    Hybrid["Hybrid Mamba+Attn"]
    DSAMamba["GPT DSA → Mamba"]

    Mg <-->|"loader_core  saver_core"| Mg
    Mg -->|"saver_core  with target TP PP"| MgLegacy
    MgLegacy -->|"loader_core"| Mg
    HF -->|"hf_gpt_loader"| Mg
    Mg -->|"hf_gpt_saver"| HF
    Mixtral -->|"loader_mixtral_hf"| Mg
    Llava <-->|"loader_llava  saver_llava  saver_hf_llava"| Mg
    Mg <-->|"hybrid_conversion  gpt_hybrid_conversion"| Hybrid
    Mg -->|"remap_gpt_dsa_to_mamba"| DSAMamba

    style Mg fill:#fff4e1
    style HF fill:#e3f2fd
    style Hybrid fill:#fce4ec
```

> 图 2：检查点格式转换矩阵。中心是 Megatron mcore 格式，可与 HF/Mixtral/LLaVA/Hybrid 互转。`saver_core` 支持目标并行度重分片（如保存时 TP=8，转换后 TP=4）。生产推荐用 [Megatron Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge) 的现成 recipe。

## 十、并行组合决策树

```mermaid
graph TD
    Start["模型  GPU  场景"]
    Q1{"单卡装得下完整模型?"}
    UseDP["纯 DP  TP=PP=1"]
    Q2{"单层装得下?"}
    Q3{"层数  > 16?"}
    UseTP["TP  单层切分"]
    UseTPPP["TP+PP"]
    Q4{"长序列  > 32K?"}
    UseCP["+CP"]
    Q5{"MoE?"}
    UseEP["+EP"]
    Q6{"显存极紧?"}
    UseFSDP["megatron-FSDP 替代 DP"]

    Start --> Q1
    Q1 -->|是| UseDP
    Q1 -->|否| Q2
    Q2 -->|是| Q3
    Q2 -->|否| UseTPPP
    Q3 -->|是| UseTPPP
    Q3 -->|否| UseTP
    UseTPPP --> Q4
    UseTP --> Q4
    Q4 -->|是| UseCP
    Q4 -->|否| Q5
    UseCP --> Q5
    Q5 -->|是| UseEP
    Q5 -->|否| Q6
    Q6 -->|是| UseFSDP
    Q6 -->|否| Done["最终配方"]

    style UseDP fill:#e3f2fd
    style UseTPPP fill:#fff4e1
    style UseFSDP fill:#fce4ec
```

> 图 3：并行组合决策树。从「单卡能否装下」出发逐级加并行维度。常用配方见下表。

### 十、常用并行组合配方

| 模型规模 | GPU 数 | TP | PP | CP | DP | EP | 场景 |
|---|---|---|---|---|---|---|---|
| 8B | 8 | 1 | 1 | 1 | 8 | 1 | 单机，FP8 提速 |
| 8B | 8 | 1 | 1 | 1 | 8 | 1 | megatron-FSDP 替代 DP |
| 70B | 64 | 8 | 4 | 1 | 2 | 1 | 多机标准 |
| 175B | 1024 | 8 | 16 | 1 | 8 | 1 | GPT-3 规模 |
| 462B | 6144 | 8 | 16 | 1 | 48 | 1 | README 基线 |
| 405B MoE | 2048 | 2 | 8 | 1 | 64 | 32 | EP 主导 |
| 长序列 1M | 256 | 1 | 1 | 32 | 8 | 1 | CP 主导 |

## 十一、SLURM 启动

参考 [skills/mcore-run-on-slurm/SKILL.md](file:///workspace/skills/mcore-run-on-slurm/SKILL.md)，最小 sbatch 骨架：

```bash
#!/bin/bash
#SBATCH --job-name=megatron_gpt
#SBATCH --nodes=4
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=8

# 关键环境变量
export CUDA_DEVICE_MAX_CONNECTIONS=1   # H100 上 TP/CP 场景关键
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=6000
export WORLD_SIZE=$(($SLURM_NNODES * 8))

srun torchrun --nproc_per_node=8 --nnodes=$SLURM_NNODES \
    --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
    pretrain_gpt.py ...
```

`CUDA_DEVICE_MAX_CONNECTIONS` 规则：

| 场景 | 取值 |
|---|---|
| H100 + TP/CP | 1（强制串行通信流，FP8 性能关键） |
| A100 + TP | 4（默认，多流并行） |
| 纯 DP（无 TP） | 不限 |

## 十二、测试三层

参考 [skills/mcore-testing/SKILL.md](file:///workspace/skills/mcore-testing/SKILL.md)：

| 层 | 目录 | 用途 | 运行方式 |
|---|---|---|---|
| Unit | [tests/unit_tests/](file:///workspace/tests/unit_tests) | 纯 Python pytest，覆盖单模块 | `pytest tests/unit_tests/test_basic.py` |
| Functional | [tests/functional_tests/](file:///workspace/tests/functional_tests) | 端到端分布式训练，对 golden values | `bash tests/functional_tests/shell_test_utils/run_ci_test.sh` |
| Performance | [tests/performance_tests/](file:///workspace/tests/performance_tests) | 性能基线对比 | `bash tests/performance_tests/shell_test_utils/run_perf_test.sh` |

### 12.1 Unit test 示例

```bash
# 单文件
pytest tests/unit_tests/test_parallel_state.py -v

# 整个目录
pytest tests/unit_tests/tensor_parallel/ -v
```

### 12.2 Functional test（需分布式环境）

functional test 由 recipe YAML 驱动，含 golden values 校验。新增/修改功能时推荐先跑 functional：

```bash
# 单个 recipe
bash tests/functional_tests/shell_test_utils/run_ci_test.sh \
    --test-case tests/functional_tests/test_cases/gpt3_8b_fp8.yaml
```

golden values 更新流程见 [tests/README.md](file:///workspace/tests/README.md)：用 `download_golden_values.py --source github --pipeline-id <run-id>` 拉取。

## 十三、常见问题排查

| 现象 | 可能原因 | 排查 |
|---|---|---|
| OOM | TP 太小或未启用 SP/CP | 增大 TP，或启用 `--sequence-parallel` |
| Loss NaN | LR 过高或 rerun 状态机触发 | 检查 `--lr`，启用 `--rerun-state-machine` 看诊断 |
| 训练慢 | `CUDA_DEVICE_MAX_CONNECTIONS` 不对 | H100 设 1，A100 设 4 |
| 检查点加载失败 | 并行度不匹配 | 用 `tools/checkpoint/convert.py` 重分片 |
| MoE 负载不均 | router 不平衡 | 调大 `--moe-aux-loss-coeff`，换 `--moe-router-load-balancing-type sinkhorn` |

## 十四、小结

本指南覆盖了从安装到生产的完整流程：PyPI/源码/NGC 三种安装 → 2-GPU 冒烟测试 → GPT/LLaMA/MoE/FSDP 四类训练 → 检查点转换 → SLURM 启动 → 三层测试。下一篇 [08-Cases-Summary.md](file:///workspace/ReadCode/08-Cases-Summary.md) 给出四个端到端案例与设计哲学总结。
