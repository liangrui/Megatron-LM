# 02 - 并行计算核心（TP/PP/CP/DP/SP/EP）

> 本篇深入 Megatron-LM 的五维并行实现。阅读前置：[01-Architecture.md](file:///workspace/ReadCode/01-Architecture.md)。

## 一、概述

Megatron-LM 把大模型训练的并行性分解为五个正交维度（外加 EP/ETP 用于 MoE）：

| 维度 | 切分对象 | 主要模块 |
|---|---|---|
| **TP** 张量并行 | 单层权重矩阵 | [tensor_parallel/](file:///workspace/megatron/core/tensor_parallel) |
| **PP** 流水并行 | 层（stage） | [pipeline_parallel/](file:///workspace/megatron/core/pipeline_parallel) |
| **DP** 数据并行 | microbatch | [distributed/](file:///workspace/megatron/core/distributed) |
| **SP** 序列并行 | 序列长度（与 TP 配合） | `tensor_parallel/mappings.py` + `packed_seq_params.py` |
| **CP** 上下文并行 | 长序列 attention | `transformer/` 内的 CP 上下文 + `datasets/data_schedule.py` |
| **EP/ETP** 专家并行 | MoE 专家 | `transformer/moe/` |

总进程数 = `TP × PP × DP × CP × EP`（EP 与 DP 共享子数据并行维度）。`ModelParallelConfig` 的 `__post_init__` 校验这些维度组合的合法性。

## 二、五维并行正交分解

```mermaid
graph TB
    subgraph World["World  N = TP × PP × DP × CP × EP"]
        subgraph DPDim["DP 维度  数据并行"]
            subgraph CPDim["CP 维度  上下文并行"]
                subgraph EPDim["EP 维度  专家并行"]
                    subgraph PPDim["PP 维度  流水并行"]
                        Stage0["Stage 0  前 L/PP 层"]
                        Stage1["Stage 1"]
                        DotN["..."]
                        StageN["Stage N  后 L/PP 层"]
                        Stage0 --> Stage1 --> DotN --> StageN
                    end
                    subgraph TPDim["TP 维度  张量并行  同一 stage 内"]
                        Rank0["TP rank 0"]
                        Rank1["TP rank 1"]
                        RankT["TP rank T-1"]
                    end
                end
            end
        end
    end

    style World fill:#e1f5ff
    style PPDim fill:#fff4e1
    style TPDim fill:#fce4ec
```

> 图 1：五维并行正交分解示意。PP 维度把层切到不同 stage，stage 间用 P2P 通信传递 activation；TP 维度在同一 stage 内切分权重矩阵，用 all-reduce/all-gather 同步；DP 维度复制整个 PP×TP×CP×EP 子模型，梯度走 all-reduce 或 reduce-scatter；CP 维度切序列长度；EP 维度切 MoE 专家。SP 是 TP 的扩展，把 LayerNorm/dropout 的序列维度也切到 TP 组。

## 三、张量并行（TP）

TP 是 Megatron 的看家本领。核心思想：把 `Y = XW` 中的权重 `W` 按列或行切到多 GPU，避免每卡存完整 W。

### 3.1 ColumnParallelLinear / RowParallelLinear

[tensor_parallel/layers.py](file:///workspace/megatron/core/tensor_parallel/layers.py) 定义两个核心类：

- **`ColumnParallelLinear`**：把 `W` 按**列**切（`W = [W_1, W_2, ..., W_n]`），每卡持有 `W_i`。`Y_i = X W_i`，输出按列分布。前向无需通信，反向需 all-reduce 梯度。适合 attention 的 QKV 投影、MLP 的第一层。
- **`RowParallelLinear`**：把 `W` 按**行**切（`W = [W_1; W_2; ...; W_n]`），输入 `X` 也按列切。`Y = Σ X_i W_i`，前向需 all-reduce 求和。适合 attention 的输出投影、MLP 的第二层。

二者组合（Column → GeLU → Row）后，整个 MLP 只在最后做一次 all-reduce，通信量与单卡相同。

### 3.2 通信原语

[tensor_parallel/mappings.py](file:///workspace/megatron/core/tensor_parallel/mappings.py) 提供：

| 函数 | 作用 | 何时用 |
|---|---|---|
| `_gather` | 沿 TP 维 all-gather | SP → TP 的反向、ColumnParallel 输出收集 |
| `_reduce` | 沿 TP 维 all-reduce | RowParallel 输出求和 |
| `_split` | 沿 TP 维切片（无通信） | 输入按 TP 切 |
| `_reduce_scatter` | reduce-scatter | SP 配合梯度分片 |
| `copy_to_tensor_model_parallel_region` | 标记后续是否需要 reduce | f 计算图钩子 |
| `reduce_from_tensor_model_parallel_region` | 标记需要 reduce | g 计算图钩子 |
| `scatter_to_tensor_model_parallel_region` | SP 切序列 | LayerNorm/dropout 前 |

### 3.3 VocabParallelCrossEntropy

[tensor_parallel/cross_entropy.py](file:///workspace/megatron/core/tensor_parallel/cross_entropy.py) 的 `VocabParallelCrossEntropy` 把词表按 TP 切，每卡只算自己持有词表片段的 logit，通过两次 all-reduce 拼出完整 softmax 损失。避免每卡存全词表 logit（131072 维 × batch 大显存开销）。

### 3.4 TP-aware RNG

[tensor_parallel/random.py](file:///workspace/megatron/core/tensor_parallel/random.py) 实现 TP 组内一致的 RNG：dropout 等随机操作在 TP 组内必须同步，否则反向重计算时随机性不一致。

## 四、流水并行（PP）

PP 把模型的不同层分到不同 stage（GPU），microbatch 在 stage 间流水。

### 4.1 调度策略

[pipeline_parallel/schedules.py](file:///workspace/megatron/core/pipeline_parallel/schedules.py) 实现三种主流调度：

| 调度 | 别名 | 特点 |
|---|---|---|
| **GPipe** | `forward_backward_pipelining_without_interleaving` | 简单：所有 forward → 所有 backward，气泡大 |
| **1F1B** | 同上（默认） | forward 与 backward 交替，气泡小，显存省 |
| **Interleaved 1F1B** | `forward_backward_pipelining_with_interleaving` | 虚拟流水（VP）：每 GPU 持有多个不连续 chunk，气泡更小 |
| **Combined 1F1B** | `forward_backward_pipelining_with_interleaving_tensor_parallel` | 1F1B + TP 通信重叠 |

[p2p_communication.py](file:///workspace/megatron/core/pipeline_parallel/p2p_communication.py) 封装 stage 间的 `send/recv`；[bridge_communicator.py](file:///workspace/megatron/core/pipeline_parallel/bridge_communicator.py) 与 [multimodule_communicator.py](file:///workspace/megatron/core/pipeline_parallel/multimodule_communicator.py) 处理多输出模块（如 MTP）的 P2P。

### 4.2 1F1B 时序

```mermaid
sequenceDiagram
    autonumber
    participant S0 as Stage 0
    participant S1 as Stage 1
    participant S2 as Stage 2
    participant S3 as Stage 3

    Note over S0,S3: Warmup 阶段  forward 填充流水线
    S0->>S1: FWD mb0
    S1->>S2: FWD mb0
    S2->>S3: FWD mb0
    S0->>S1: FWD mb1
    S1->>S2: FWD mb1

    Note over S0,S3: Steady 阶段  1F1B 交替
    S3->>S2: BWD mb0
    S2->>S1: BWD mb0
    S0->>S1: FWD mb2
    S1->>S2: FWD mb2
    S2->>S3: FWD mb1
    S3->>S2: BWD mb1

    Note over S0,S3: Cooldown 阶段  排空剩余 backward
    S2->>S1: BWD mb1
    S1->>S0: BWD mb0
    S1->>S0: BWD mb1
    S0->>S0: BWD mb2
```

> 图 2：1F1B 调度时序（4 stage, 3 microbatch）。三个阶段：Warmup（填充流水线）→ Steady（一 forward 一 backward 交替，气泡最小）→ Cooldown（排空剩余 backward）。Interleaved 1F1B 通过让每 GPU 持有多个不连续 chunk 进一步缩小气泡，代价是 P2P 通信次数增加。

### 4.3 层布局

[transformer/pipeline_parallel_layer_layout.py](file:///workspace/megatron/core/transformer/pipeline_parallel_layer_layout.py) 定义层在 stage 间的分配策略，支持均匀切分、MTP 块单独成 stage、embedding 单独 stage 等。

### 4.4 细粒度 activation offload

[fine_grained_activation_offload.py](file:///workspace/megatron/core/pipeline_parallel/fine_grained_activation_offload.py) 允许把 PP 间传递的 activation 卸到 CPU，按需取回，省显存。参考 [docs/images/fine_grained_activation_offloading/offloading_and_recomputing.png](file:///workspace/docs/images/fine_grained_activation_offloading/offloading_and_recomputing.png)。

## 五、上下文并行（CP）

CP 把长序列切到多 GPU 并行计算 attention。注意：attention 的 causal mask 让每个 query token 只关注前面的 key，所以 CP 切序列后需要跨 GPU 交换 KV。

### 5.1 实现位置

- **上下文对象**：`megatron/core/inference/contexts/` 与训练侧的 attention 上下文（`transformer/attention.py` 内）
- **数据调度**：[datasets/data_schedule.py](file:///workspace/megatron/core/datasets/data_schedule.py) 的 `HybridCPDataLoaderWrapper`，处理变长样本的 CP 分配
- **进程组**：`ProcessGroupCollection.cp` / `tp_cp` / `hcp`（hierarchical CP）

### 5.2 Hybrid CP

`ModelParallelConfig.hybrid_context_parallel=True` 启用混合 CP：用 a2a + p2p 两种通信类型分层，`hierarchical_context_parallel_sizes` 指定每层大小。配合 `max_seqlen_per_dp_cp_rank` 处理变长打包样本的负载均衡。详见 [docs/images/context_parallel/CP_overview.png](file:///workspace/docs/images/context_parallel/CP_overview.png)。

## 六、数据并行（DP）与 megatron-FSDP

DP 是最朴素的并行：每 GPU 持有完整模型副本，梯度 all-reduce。Megatron 在此基础上提供两个增强：

### 6.1 DistributedOptimizer（ZeRO-2 风格）

[optimizer/distrib_optimizer.py](file:///workspace/megatron/core/optimizer/distrib_optimizer.py) 把优化器状态按 DP 维度切分，梯度用 reduce-scatter 而非 all-reduce，每卡只更新自己分片的参数再 all-gather 回去。省优化器状态显存。参考 [docs/images/distrib_optimizer/sharding_scheme.png](file:///workspace/docs/images/distrib_optimizer/sharding_scheme.png)。

### 6.2 megatron-FSDP（ZeRO-3 风格）

[distributed/fsdp/](file:///workspace/megatron/core/distributed/fsdp) 是 Megatron 原生 FSDP 实现（区别于 PyTorch 内置的 `torch.distributed.fsdp`）：

| 文件 | 作用 |
|---|---|
| `experimental/dbuffer.py` | Double buffer，参数 gather 与计算重叠 |
| `fully_shard.py` | 核心 shard 逻辑 |
| `layout.py` | 参数布局 |
| `placement.py` | 分片放置策略 |
| `parameter_group.py` | 参数分组 |
| `mcore_fsdp_adapter.py` | 适配 mcore 模型 |
| `mixed_sharding.py` | 混合分片（部分参数 FSDP，部分 DDP） |
| `uneven_sharding.py` | 不均匀分片 |
| `sharded_quantization.py` | 分片量化（FP8/FP4） |
| `quantized_param_gather.py` | 量化参数 gather |

参考 [docs/images/megatron_fsdp/DDP_vs_FSDP.png](file:///workspace/docs/images/megatron_fsdp/DDP_vs_FSDP.png) 与 `hfsdp.png`（Hierarchical FSDP）。

### 6.3 DDP vs FSDP 通信对比

```mermaid
graph LR
    subgraph DDP["DDP  传统数据并行"]
        direction TB
        D1["每卡持有完整参数 P"]
        D2["前向：无通信"]
        D3["反向：all-reduce 梯度  通信量  2N"]
        D4["优化器：每卡更新全参数"]
        D1 --> D2 --> D3 --> D4
    end
    subgraph FSDP["FSDP  ZeRO-3"]
        direction TB
        F1["每卡持有分片 P_i  1/N"]
        F2["前向前：all-gather 恢复 P  通信量  2N"]
        F3["前向后：释放 P  仅留 P_i"]
        F4["反向前：all-gather 恢复 P"]
        F5["反向后：reduce-scatter 梯度  通信量  2N  并更新 P_i"]
        F1 --> F2 --> F3 --> F4 --> F5
    end

    style DDP fill:#e3f2fd
    style FSDP fill:#fce4ec
```

> 图 3：DDP vs FSDP 通信对比。DDP 通信量恒定（一次 all-reduce），但每卡存全参数；FSDP 通信量翻倍（gather + reduce-scatter），但参数/梯度/优化器状态都按 N 分片，可训练远超单卡显存的模型。megatron-FSDP 的 `dbuffer` 通过双缓冲让 gather 与计算重叠，掩盖额外通信。

## 七、序列并行（SP）

SP 是 TP 的扩展：把 LayerNorm/dropout 等的序列维度也切到 TP 组，省激活显存（对 20B+ 模型显著）。

### 7.1 数据流

正常 TP 下，LayerNorm 在每卡都对完整序列计算；SP 下，序列被切到 TP 组，LayerNorm 只算自己那段，进 ColumnParallel 前再 all-gather 恢复。

### 7.2 PackedSeqParams

[packed_seq_params.py](file:///workspace/megatron/core/packed_seq_params.py) 定义 THD 打包序列元数据：

```python
@dataclass
class PackedSeqParams:
    cu_seqlens_q: torch.Tensor = None  # cumulative query seq lens
    cu_seqlens_kv: torch.Tensor = None
    cu_seqlens_q_padded: torch.Tensor = None
    cu_seqlens_kv_padded: torch.Tensor = None
    max_seqlen_q: int = None
    max_seqlen_kv: int = None
    cp_group: ... = None
    total_tokens: int = None
```

`__post_init__` 预计算 `seq_idx` 供 Mamba CUDA graph 兼容。THD（Token-Head-Depth）格式让多个变长样本打包成一维张量，配合 `cu_seqlens` 索引边界，避免 padding 浪费。

## 八、专家并行（EP/ETP）

EP 用于 MoE：把不同专家分到不同 GPU。ETP 是专家内部的 TP（同一专家的权重再切）。

- **EP**：`expert_model_parallel_size`，进程组 `ProcessGroupCollection.ep`
- **ETP**：`expert_tensor_parallel_size`，进程组 `expt_tp`
- **路由**：每 token 由 router 选 top-k 专家，token dispatcher 跨 EP 组路由 token

详见 [03-Transformer-Core.md](file:///workspace/ReadCode/03-Transformer-Core.md) 的 MoE 章节。

## 九、进程组初始化

[parallel_state.py](file:///workspace/megatron/core/parallel_state.py) 的 `initialize_model_parallel(...)` 在启动期被 [initialize.py](file:///workspace/megatron/training/initialize.py) 调用，构造所有进程组。其拓扑构造逻辑：

```mermaid
graph TB
    Start["initialize_model_parallel  tensor_model_parallel_size  pipeline_model_parallel_size  virtual_pipeline_model_parallel_size  ..."]
    Check["校验  TP × PP × DP × CP × EP  =  world_size"]
    CreateTP["create_group  TP 组  连续 rank"]
    CreatePP["create_group  PP 组  跨 TP stride"]
    CreateMP["create_group  MP 组  TP × PP"]
    CreateDP["create_group  DP 组  跨 MP stride"]
    CreateCP["create_group  CP 组"]
    CreateEmb["create_group  embedding 组"]
    CreateEP["create_group  EP 组  子 DP 维"]
    CreateHCP["create_group  HCP 组  分层"]
    Bind["写入 parallel_state 全局  与  ProcessGroupCollection"]

    Start --> Check
    Check --> CreateTP
    CreateTP --> CreatePP
    CreatePP --> CreateMP
    CreateMP --> CreateDP
    CreateDP --> CreateCP
    CreateCP --> CreateEmb
    CreateEmb --> CreateEP
    CreateEP --> CreateHCP
    CreateHCP --> Bind

    style Start fill:#e1f5ff
    style Bind fill:#fff4e1
```

> 图 4：进程组初始化拓扑构造流程。`create_group` 是底层原语，根据 rank 分配策略（连续/stride）切出子组。所有组构造完成后同时写入 `parallel_state` 全局态与 `ProcessGroupCollection` 容器，保证双轨一致。EP 组在 DP 维度内进一步切分（子数据并行）。

## 十、并行组合配方

实际训练中各维度如何搭配？下表给常见组合（更多见 [07-Usage-Guide.md](file:///workspace/ReadCode/07-Usage-Guide.md)）：

| 模型规模 | GPU 数 | TP | PP | CP | DP | EP | 备注 |
|---|---|---|---|---|---|---|---|
| 8B | 8 | 2 | 1 | 1 | 4 | 1 | 单机 |
| 70B | 64 | 8 | 4 | 1 | 2 | 1 | 多机 |
| 175B | 1024 | 8 | 16 | 1 | 8 | 1 | GPT-3 规模 |
| 462B | 6144 | 8 | 16 | 1 | 48 | 1 | README 基线 |
| 405B MoE | 2048 | 2 | 8 | 1 | 64 | 32 | EP 与 DP 共享子维 |
| 长序列 1M | 256 | 1 | 1 | 32 | 8 | 1 | CP 主导 |

## 十一、小结

Megatron-LM 通过 TP/PP/DP/CP/SP/EP 六个正交维度组合实现任意规模训练。TP 切权重、PP 切层、DP 切数据、CP 切序列、SP 优化 TP 显存、EP 切 MoE 专家。所有进程组在 `initialize_model_parallel` 中一次性构造并双轨绑定到全局态与 `ProcessGroupCollection` 容器。下一篇 [03-Transformer-Core.md](file:///workspace/ReadCode/03-Transformer-Core.md) 将深入 Transformer 模型核心，看这些并行如何被嵌入到层实现中。
