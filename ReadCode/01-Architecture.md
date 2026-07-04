# 01 - 整体架构与代码组织

> 本篇为「分」的第一篇，深入 Megatron-LM 的代码组织、入口与 builder 关系、模块依赖、进程组双轨架构与配置数据类层级。阅读前置：[00-Overview.md](file:///workspace/ReadCode/00-Overview.md)。

## 一、概述

Megatron-LM 的代码组织遵循「**入口脚本薄、训练循环厚、核心库正交**」的原则。入口脚本只负责数据/loss/forward 钩子注入，真正的训练逻辑在 `megatron/training/training.py` 的 `pretrain(...)` 主循环，模型与并行算子则在 `megatron/core/` 各子包中正交分解。本篇解决三个问题：

1. 用户脚本如何通过 builder/provider 注入到训练循环？
2. `megatron/core` 与 `megatron/training` 各自的模块职责是什么，依赖方向如何？
3. 旧的 `parallel_state` 全局态与新 `ProcessGroupCollection` 容器如何共存与迁移？

## 二、入口与 builder 关系

### 2.1 入口脚本四件套

每个 `pretrain_*.py` 都遵循同一个骨架（以 [pretrain_gpt.py](file:///workspace/pretrain_gpt.py#L1-L100) 为例）：

1. **捕获启动时间**：`_PROGRAM_START_TIME = time.time()` 在所有重 import 之前
2. **抑制非 rank0 警告**：`warnings.filterwarnings("ignore")`
3. **导入 builder + provider**：`from gpt_builders import gpt_builder` + `from model_provider import model_provider`
4. **构造并调用 `pretrain(...)`**：传入 `forward_step`、`loss_func`、`train_valid_test_datasets_provider`、`model_provider`、`ModelType.encoder_or_decoder`

### 2.2 builder 选择 spec

[gpt_builders.py](file:///workspace/gpt_builders.py#L25-L80) 的 `gpt_builder` 根据 args 选择层 spec：

```mermaid
graph TD
    Start["gpt_builder  args  pre_process  post_process  vp_stage  config"]
    CheckSpec{"args.spec  不为空?"}
    UseSpec["import_module  args.spec  加载用户自定义 spec"]
    CheckExp{"experimentalAttentionVariant?"}
    UseExp["get_transformer_block_with_experimental_attention_variant_spec"]
    CheckMoE{"args.num_experts  MoE?"}
    UseMoE["get_gpt_decoder_block_spec  block spec"]
    CheckHetero{"heterogeneous_layers_config_path?"}
    UseHetero["get_gpt_heterogeneous_layer_spec"]
    CheckImpl{"transformer_impl  ==  transformer_engine?"}
    UseTE["get_gpt_layer_with_transformer_engine_spec"]
    UseLocal["get_gpt_layer_local_spec"]
    BuildMTP["构建 mtp_block_spec  若 mtp_num_layers"]
    BuildModel["GPTModel  config  transformer_layer_spec  mtp_block_spec  ..."]

    Start --> CheckSpec
    CheckSpec -->|是| UseSpec
    CheckSpec -->|否| CheckExp
    CheckExp -->|是| UseExp
    CheckExp -->|否| CheckMoE
    CheckMoE -->|是| UseMoE
    CheckMoE -->|否| CheckHetero
    CheckHetero -->|是| UseHetero
    CheckHetero -->|否| CheckImpl
    CheckImpl -->|是| UseTE
    CheckImpl -->|否| UseLocal
    UseSpec --> BuildMTP
    UseExp --> BuildMTP
    UseMoE --> BuildMTP
    UseHetero --> BuildMTP
    UseTE --> BuildMTP
    UseLocal --> BuildMTP
    BuildMTP --> BuildModel

    style Start fill:#e1f5ff
    style BuildModel fill:#fff4e1
```

> 图 1：gpt_builder 的 spec 选择决策树。优先级从上到下：用户自定义 spec → 实验性 attention 变体 → MoE block spec → 异构层 spec → TE/local 层 spec。选定后还会构建 MTP block spec（若启用 `--mtp-num-layers`），最终实例化 `GPTModel`。

### 2.3 model_provider 注入点

[model_provider.py](file:///workspace/model_provider.py#L20-L60) 是用户脚本与 builder 之间的薄封装：

```python
def model_provider(model_builder, pre_process=True, post_process=True,
                   vp_stage=None, config=None, pg_collection=None):
    args = get_args()
    if args.record_memory_history:
        # 注册 OOM observer，捕获显存快照
        ...
    if has_nvidia_modelopt and getattr(args, 'modelopt_enabled', False):
        model_builder = modelopt_gpt_hybrid_builder  # 切换到 ModelOpt builder
    return model_builder(args, pre_process, post_process, vp_stage,
                         config=config, pg_collection=pg_collection)
```

关键点：
- `model_builder` 是可调用对象（`gpt_builder` / `hybrid_builder` / `modelopt_gpt_hybrid_builder`），由调用方注入，实现策略模式
- `record_memory_history` 是 OOM 调试钩子，会在 OOM 时 dump `oom_rank-<rank>_<path>.pickle`
- ModelOpt 启用时透明切换 builder，无需改用户脚本

### 2.4 四个入口的差异

| 入口 | builder | 数据集 | 特殊性 |
|---|---|---|---|
| [pretrain_gpt.py](file:///workspace/pretrain_gpt.py) | `gpt_builder` | GPT/FIM/SFT/Mock | 支持 MTP rank、embedding rank、VP stage、Hybrid CP |
| [pretrain_hybrid.py](file:///workspace/pretrain_hybrid.py) | `hybrid_builder` | GPT（无 FIM） | Mamba+Attention 混合，需 `--spec` |
| [pretrain_mamba.py](file:///workspace/pretrain_mamba.py) | `mamba_builder`（= `hybrid_builder` 别名） | 同 hybrid | **已弃用**，`runpy.run_path` 转发 |
| [pretrain_vlm.py](file:///workspace/pretrain_vlm.py) | 内置 provider | LLaVA 多模态 | vision/projection 配置分离（CP=1, SP off），image-token padding |

## 三、megatron/core 顶层模块一览

`megatron/core/` 是 GPU 优化构建块库。下表列出顶层模块（不含子包）的职责与关键类。

| 模块 | 职责 | 关键类/函数 |
|---|---|---|
| [parallel_state.py](file:///workspace/megatron/core/parallel_state.py) | MPU 进程组全局态（兼容点） | `initialize_model_parallel`, `get_tensor_model_parallel_group` |
| [model_parallel_config.py](file:///workspace/megatron/core/model_parallel_config.py) | 并行/混合精度配置数据类 | `ModelParallelConfig` |
| [process_groups_config.py](file:///workspace/megatron/core/process_groups_config.py) | 进程组容器（新） | `ProcessGroupCollection`, `ProcessGroupHelperMeta` |
| [utils.py](file:///workspace/megatron/core/utils.py) | 通用工具 | `GlobalMemoryBuffer`, `StragglerDetector`, `get_batch_on_this_tp_rank`, `init_method_normal` |
| [activations.py](file:///workspace/megatron/core/activations.py) | JIT 融合激活函数 | `squared_relu`, `quick_gelu`, `fast_gelu` |
| [recompute.py](file:///workspace/megatron/core/recompute.py) | 激活检查点 forward | `checkpointed_forward` |
| [num_microbatches_calculator.py](file:///workspace/megatron/core/num_microbatches_calculator.py) | microbatch 计算 | `init_num_microbatches_calculator`, `get_num_microbatches` |
| [optimizer_param_scheduler.py](file:///workspace/megatron/core/optimizer_param_scheduler.py) | LR/WD 调度 | `OptimizerParamScheduler`, `ParamGroupOverride` |
| [packed_seq_params.py](file:///workspace/megatron/core/packed_seq_params.py) | THD 打包序列元数据 | `PackedSeqParams` |
| [fp8_utils.py](file:///workspace/megatron/core/fp8_utils.py) | FP8 上下文管理 | `Fp8Recipe`, `get_fp8_context`, `HAVE_TE` |
| [fp4_utils.py](file:///workspace/megatron/core/fp4_utils.py) | FP4 (NVFP4) 上下文 | `get_fp4_context`, `HAVE_TE_FP4_TENSOR_CLASS` |
| [full_cuda_graph.py](file:///workspace/megatron/core/full_cuda_graph.py) | 整迭代 CUDA Graph 捕获 | `FullCudaGraphWrapper`, `get_shared_capture_stream` |
| [hyper_comm_grid.py](file:///workspace/megatron/core/hyper_comm_grid.py) | N 维通信超立方 | `HyperCommGrid`, `_RankViewSpec` |
| [rerun_state_machine.py](file:///workspace/megatron/core/rerun_state_machine.py) | NaN/spiky loss 归因 | `RerunStateMachine`, `validate_result` |
| [fault_injector.py](file:///workspace/megatron/core/fault_injector.py) | 故障注入测试 | `FaultInjectorConfig`, `setup_fault_injection` |
| [timers.py](file:///workspace/megatron/core/timers.py) | 计时器 | `TimerBase`, `Timers` |
| [enums.py](file:///workspace/megatron/core/enums.py) | 枚举 | `ModelType`, `Fp8Recipe`, `Fp4Recipe` |
| [inference_params.py](file:///workspace/megatron/core/inference_params.py) | 兼容 shim | `InferenceParams` (= `StaticInferenceContext`) |

子包概览见 [00-Overview.md](file:///workspace/ReadCode/00-Overview.md) 图 1，本系列后续 `02`~`06` 篇分别深入。

## 四、megatron/training 模块一览

`megatron/training/` 位于 mcore 之上、用户脚本之下，承载训练循环与编排逻辑。

| 模块 | 职责 |
|---|---|
| [training.py](file:///workspace/megatron/training/training.py) | `pretrain(...)` 主循环、train/eval step、checkpoint 调度 |
| [initialize.py](file:///workspace/megatron/training/initialize.py) | `initialize_megatron`：torch.distributed、seed、MPU、tokenizer、fused ops、rerun、FT |
| [arguments.py](file:///workspace/megatron/training/arguments.py) | `add_megatron_arguments` + `parse_and_validate_args` |
| [argument_utils.py](file:///workspace/megatron/training/argument_utils.py) | `ArgumentGroupFactory` + `*_config_from_args` 容器构建 |
| [yaml_arguments.py](file:///workspace/megatron/training/yaml_arguments.py) | YAML 配置 + 环境变量替换 |
| [checkpointing.py](file:///workspace/megatron/training/checkpointing.py) | `save_checkpoint` / `load_checkpoint`（走 dist_checkpointing 策略） |
| [global_vars.py](file:///workspace/megatron/training/global_vars.py) | 单例访问器：`get_args` / `get_tokenizer` / `get_timers` / `get_wandb_writer` 等 |
| [async_utils.py](file:///workspace/megatron/training/async_utils.py) | `AsyncCallsQueue` 异步检查点队列 |
| [dist_signal_handler.py](file:///workspace/megatron/training/dist_signal_handler.py) | 分布式 SIGTERM/SIGINT 优雅退出 |
| [inprocess_restart.py](file:///workspace/megatron/training/inprocess_restart.py) | 进程内重启（不退出 Python） |
| [theoretical_memory_usage.py](file:///workspace/megatron/training/theoretical_memory_usage.py) | 显存解析估算 `compute_weight_and_optimizer_memory` |
| [log_handler.py](file:///workspace/megatron/training/log_handler.py) | 日志过滤 handler |
| [ft_integration.py](file:///workspace/megatron/training/ft_integration.py) | 故障容忍集成 |

子包：`config/`（配置数据类容器）、`datasets/`（data_samplers、fim_dataset、sft_dataset）、`distillation/`（cached_logits_loss、logits_saver）、`models/`（base、gpt、hybrid、`GPTModelBuilder`、`HybridModelBuilder`）、`utils/`。

## 五、模块依赖关系

下图展示核心模块间的依赖方向（箭头表示「依赖于」）。重要约束：**`megatron/core` 不依赖 `megatron/training`**——单向依赖保证 mcore 可独立发布为 PyPI 包。

```mermaid
graph LR
    subgraph User["用户脚本层"]
        PreGPT["pretrain_gpt.py"]
        PreHyb["pretrain_hybrid.py"]
        PreVLM["pretrain_vlm.py"]
    end
    subgraph Bridge["桥接层"]
        MP["model_provider.py"]
        GPTB["gpt_builders.py"]
        HybB["hybrid_builders.py"]
    end
    subgraph Train["megatron/training"]
        Tr["training.py"]
        Init["initialize.py"]
        Arg["arguments.py"]
        CkptT["checkpointing.py"]
        GV["global_vars.py"]
        Async["async_utils.py"]
    end
    subgraph Core["megatron/core"]
        PS["parallel_state.py"]
        MPC["model_parallel_config.py"]
        PGC["process_groups_config.py"]
        Tf["transformer/"]
        TP["tensor_parallel/"]
        PP["pipeline_parallel/"]
        Dist["distributed/"]
        Opt["optimizer/"]
        Data["datasets/"]
        DCkpt["dist_checkpointing/"]
    end

    PreGPT --> MP
    PreGPT --> GPTB
    PreHyb --> MP
    PreHyb --> HybB
    PreVLM --> MP
    MP --> Train
    GPTB --> Core
    HybB --> Core
    Tr --> Init
    Tr --> CkptT
    Tr --> Opt
    Tr --> Dist
    Tr --> GV
    Init --> PS
    CkptT --> DCkpt
    Tf --> TP
    Tf --> PP
    Opt --> Dist
    Dist --> PS
    PGC --> PS

    style User fill:#e3f2fd
    style Train fill:#fff8e1
    style Core fill:#fce4ec
```

> 图 2：模块依赖 DAG。蓝色用户脚本 → 米黄色训练层 → 粉色核心库，箭头严格自上而下。`process_groups_config.py` 是例外：它位于 mcore 内但需要读 `parallel_state`（兼容点），这是迁移期的临时状态。`megatron/core` 整体不向上依赖 `megatron/training`。

## 六、进程组双轨架构

### 6.1 旧轨：parallel_state 全局态

[parallel_state.py](file:///workspace/megatron/core/parallel_state.py) 维护一组模块级全局变量（`_TENSOR_MODEL_PARALLEL_GROUP` 等），通过 `get_tensor_model_parallel_group()` 等 getter 暴露。`initialize_model_parallel(...)` 在启动时构造所有进程组并写入全局。这是历史最早的方式，调用方便但难以测试与隔离。

### 6.2 新轨：ProcessGroupCollection 容器

[process_groups_config.py](file:///workspace/megatron/core/process_groups_config.py#L26-L80) 定义 `@dataclass ProcessGroupCollection`，把所有进程组聚合为单一类型化容器：

```python
@dataclass
class ProcessGroupCollection:
    # Model Parallelism Process Groups
    tp: torch.distributed.ProcessGroup = field(init=False)
    pp: torch.distributed.ProcessGroup = field(init=False)
    mp: torch.distributed.ProcessGroup = field(init=False)
    embd: torch.distributed.ProcessGroup = field(init=False)
    pos_embd: torch.distributed.ProcessGroup = field(init=False)
    cp: torch.distributed.ProcessGroup = field(init=False)
    tp_cp: torch.distributed.ProcessGroup = field(init=False)
    hcp: ...  # hierarchical CP groups
    ep: torch.distributed.ProcessGroup = field(init=False)
    expt_tp: torch.distributed.ProcessGroup = field(init=False)
    tp_ep: torch.distributed.ProcessGroup = field(init=False)
    tp_ep_pp: torch.distributed.ProcessGroup = field(init=False)
    # Data Parallelism Process Groups
    dp: torch.distributed.ProcessGroup = field(init=False)
    dp_cp: torch.distributed.ProcessGroup = field(init=False)
    expt_dp: torch.distributed.ProcessGroup = field(init=False)
    intra_dp_cp: torch.distributed.ProcessGroup = field(init=False)
    intra_expt_dp: torch.distributed.ProcessGroup = field(init=False)
    inter_dist_opt: torch.distributed.ProcessGroup = field(init=False)
```

用法（来自 docstring）：

```python
pgs = ProcessGroupCollection()
pgs.tp = tp_group
pgs.pp = pp_group
pgs.dp = dp_group
model = TransformerModel(..., pg_collection=pgs)
ddp_model = DistributedDataParallel(..., pg_collection=pgs)
finalize_model_grads(..., pg_collection=pgs)
```

### 6.3 共存与迁移路径

```mermaid
graph TB
    subgraph Old["旧轨  全局态"]
        PS["parallel_state.py"]
        GetTP["get_tensor_model_parallel_group"]
        GetPP["get_pipeline_model_parallel_group"]
        GetCP["get_context_parallel_group"]
        GetEP["get_expert_model_parallel_group"]
    end
    subgraph New["新轨  容器"]
        PGC["ProcessGroupCollection"]
        PgsTP["pgs.tp"]
        PgsPP["pgs.pp"]
        PgsCP["pgs.cp"]
        PgsEP["pgs.ep"]
    end
    subgraph Bootstrap["启动期  兼容点"]
        Init["initialize_model_parallel"]
        Bind["初始化 pgs  并写入 parallel_state 全局"]
    end
    subgraph Consumer["消费方"]
        OldCons["旧代码  直接调 get_*_group"]
        NewCons["新代码  接收 pg_collection 参数"]
    end

    Init --> PS
    Init --> Bind
    Bind --> PGC
    Bind --> PS
    PS --> GetTP
    PS --> GetPP
    PS --> GetCP
    PS --> GetEP
    GetTP --> OldCons
    PGC --> PgsTP
    PGC --> PgsPP
    PGC --> PgsCP
    PGC --> PgsEP
    PgsTP --> NewCons
    PgsPP --> NewCons
    PgsCP --> NewCons
    PgsEP --> NewCons

    style Old fill:#ffe0e0
    style New fill:#e0ffe0
    style Bootstrap fill:#fff4e1
```

> 图 3：进程组双轨架构。启动期 `initialize_model_parallel` 同时填充旧全局态与新容器，二者并存。`parallel_state.py` 与 `process_groups_config.py` 是 [AGENTS.md](file:///workspace/AGENTS.md) 明确允许的兼容点；`megatron/core` 新增生产代码必须走新轨（接收 `pg_collection` 参数或显式 `ProcessGroup`），不允许直接读 `get_*_group()`。`ProcessGroupHelperMeta` 元类额外保护 `virtual_pipeline_model_parallel_size` 不能直接赋值，必须走 setter。

### 6.4 迁移规则速查

| 场景 | 允许直接读 `parallel_state.get_*_group()`？ |
|---|---|
| `megatron/core/parallel_state.py` 自身 | 是（兼容点） |
| `megatron/core/process_groups_config.py` | 是（兼容点） |
| `megatron/core` 的初始化/bootstrap 代码 | 是（构造 `ProcessGroupCollection` 时） |
| `megatron/core` 的测试代码 | 是 |
| `megatron/core` 的迁移 fallback（带显式注释） | 是 |
| `megatron/core` 其他新增生产代码 | **否**——必须接收 `pg_collection` 或 `ProcessGroup` |
| `megatron/training` 训练循环代码 | 不强制（本规则针对 mcore 库） |

## 七、配置数据类层级

Megatron-LM 用嵌套 `@dataclass` 表达配置层级。下图展示主要配置类的继承与组合关系。

```mermaid
classDiagram
    class ModelParallelConfig {
        +int tensor_model_parallel_size
        +int pipeline_model_parallel_size
        +int virtual_pipeline_model_parallel_size
        +bool sequence_parallel
        +int context_parallel_size
        +int expert_model_parallel_size
        +int expert_tensor_parallel_size
        +str fp16
        +str bf16
        +dtype params_dtype
        +Callable grad_sync_func
        +Callable param_sync_func
        +Callable moe_grad_sync_func
        +__post_init__()
    }
    class TransformerConfig {
        +int num_layers
        +int hidden_size
        +int num_attention_heads
        +int num_query_groups
        +int ffn_hidden_size
        +str activation_func
        +int kv_channels
        +int max_position_embeddings
        +bool apply_query_key_layer_scaling
    }
    class MLATransformerConfig {
        +int q_lora_rank
        +int kv_lora_rank
        +int qk_head_dim
        +int qk_pos_emb_head_dim
        +int v_head_dim
        +bool qk_rope_after_norm
    }
    class OptimizerConfig {
        +str optimizer
        +float lr
        +float weight_decay
        +float clip_grad
        +bool use_distributed_optimizer
        +bool bf16
        +bool fp16
    }
    class PretrainConfigContainer {
        +SchedulerConfig scheduler
        +TrainingConfig training
        +ValidationConfig validation
        +RNGConfig rng
        +LoggerConfig logger
        +CheckpointConfig checkpoint
        +ProfilerConfig profiler
    }

    ModelParallelConfig <|-- TransformerConfig
    TransformerConfig <|-- MLATransformerConfig
    PretrainConfigContainer *-- SchedulerConfig
    PretrainConfigContainer *-- TrainingConfig
    PretrainConfigContainer *-- CheckpointConfig
```

> 图 4：配置数据类继承与组合关系。`ModelParallelConfig` 是基类（含所有并行/混合精度字段）；`TransformerConfig` 扩展模型结构字段；`MLATransformerConfig` 进一步扩展 DeepSeek V3 风格的 MLA 参数。`PretrainConfigContainer` 是组合容器，把 scheduler/training/validation 等子配置打包，由 `pretrain_cfg_container_from_args` 在启动期构建。

## 八、`__post_init__` 校验的重要性

`ModelParallelConfig` 的 `__post_init__` 是兼容性约束的核心（[model_parallel_config.py](file:///workspace/megatron/core/model_parallel_config.py)）。新增字段时务必检查其校验逻辑，常见校验：

- `expert_tensor_parallel_size` 未指定时默认等于 `tensor_model_parallel_size`
- `sequence_parallel=True` 要求 `tensor_model_parallel_size > 1`
- `pipeline_model_parallel_size > 1` 时 `context_parallel_size` 与 `virtual_pipeline_model_parallel_size` 的组合约束
- FP8/FP4 与 `params_dtype` 的兼容性

忽略 `__post_init__` 校验是常见踩坑点——直接构造 config 跳过校验会导致运行期错误难定位。

## 九、小结

Megatron-LM 的代码组织遵循单向依赖：用户脚本 → 桥接层（`model_provider` + builders）→ `megatron/training` → `megatron/core`。核心库内部通过 `parallel_state`（旧全局）与 `ProcessGroupCollection`（新容器）双轨架构支撑所有进程组访问，新增 mcore 生产代码必须走新轨。配置通过嵌套 `@dataclass` 表达，`__post_init__` 是兼容性校验的咽喉。

下一篇 [02-Parallelism-Core.md](file:///workspace/ReadCode/02-Parallelism-Core.md) 将深入五维并行的实现细节。
