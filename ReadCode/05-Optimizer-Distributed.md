# 05 - 优化器与分布式参数

> 本篇深入 `megatron/core/optimizer/` 与 `megatron/core/distributed/`，覆盖优化器层级、DistributedOptimizer、Layer-wise 优化器、DDP/FSDP、梯度同步回调链。阅读前置：[04-Training-Loop.md](file:///workspace/ReadCode/04-Training-Loop.md)。

## 一、概述

Megatron 的优化器与分布式参数系统是「两件事一个目标」：

1. **优化器本身**：`optimizer/` 提供 `MegatronOptimizer` 基类，支持 Adam/AdamW/SGD/Muon 等，并通过 `DistributedOptimizer` 实现 ZeRO-2 风格的优化器状态分片
2. **梯度同步**：`distributed/` 提供 DDP/FSDP 两种数据并行实现，负责把各 rank 的梯度同步起来

二者通过 `ModelParallelConfig` 中的回调钩子（`grad_sync_func` / `param_sync_func` / `moe_grad_sync_func` / `mtp_grad_sync_func`）解耦——优化器不直接知道并行拓扑，而是通过回调注入同步逻辑。

## 二、optimizer/ 模块一览

| 文件 | 作用 | 关键类 |
|---|---|---|
| [optimizer_config.py](file:///workspace/megatron/core/optimizer/optimizer_config.py) | 优化器配置数据类 | `OptimizerConfig` |
| [optimizer.py](file:///workspace/megatron/core/optimizer/optimizer.py) | 优化器基类与工厂 | `MegatronOptimizer` |
| [distrib_optimizer.py](file:///workspace/megatron/core/optimizer/distrib_optimizer.py) | 分布式优化器（ZeRO-2） | `DistributedOptimizer` |
| [layer_wise_optimizer.py](file:///workspace/megatron/core/optimizer/layer_wise_optimizer.py) | 逐层优化器 | `LayerWiseOptimizer` |
| [grad_scaler.py](file:///workspace/megatron/core/optimizer/grad_scaler.py) | FP16 loss scaler | `GradScaler` |
| [clip_grads.py](file:///workspace/megatron/core/optimizer/clip_grads.py) | 梯度裁剪 | `clip_grad_norm_fp32` 等 |
| [param_layout.py](file:///workspace/megatron/core/optimizer/param_layout.py) | 参数布局 | `ParamLayout` |
| [optimizer_cuda_graph.py](file:///workspace/megatron/core/optimizer/optimizer_cuda_graph.py) | 优化器 CUDA Graph | `OptimizerCudaGraph` |
| [emerging_optimizers.py](file:///workspace/megatron/core/optimizer/emerging_optimizers.py) | 新兴优化器（Muon 等） | `EmergingOptimizer` |
| [muon.py](file:///workspace/megatron/core/optimizer/muon.py) | Muon 优化器 | `Muon` |
| [qk_clip.py](file:///workspace/megatron/core/optimizer/qk_clip.py) | QK clip（防止 attention 不稳定） | `qk_clip_global_norm` |
| [cpu_offloading/hybrid_optimizer.py](file:///workspace/megatron/core/optimizer/cpu_offloading/hybrid_optimizer.py) | CPU 卸载混合优化器 | `HybridOptimizer` |

## 三、MegatronOptimizer 基类

[optimizer.py](file:///workspace/megatron/core/optimizer/optimizer.py) 的 `MegatronOptimizer` 包装 `torch.optim.Optimizer`，扩展：

- `get_loss_scale()`：FP16 loss scale
- `scale_loss(loss)`：在 backward 前放大 loss
- `clip_grad_norm(total_norm)`：跨 rank 同步裁剪
- `step()`：可选 CUDA Graph 捕获
- `state_dict()` / `load_state_dict()`：含 distributed optimizer 的分片状态

## 四、DistributedOptimizer（ZeRO-2）

[distrib_optimizer.py](file:///workspace/megatron/core/optimizer/distrib_optimizer.py) 实现 ZeRO-2 风格：把优化器状态按 DP 维度切分，每卡只更新自己分片的参数。

### 4.1 分片方案

```mermaid
graph TB
    subgraph Param["参数 P  shape  M x N"]
        P0["shard 0  rank 0"]
        P1["shard 1  rank 1"]
        Pn["shard N-1  rank N-1"]
    end
    subgraph Grad["梯度 G  反向后 reduce-scatter"]
        G0["G shard 0 → rank 0"]
        G1["G shard 1 → rank 1"]
        Gn["G shard N-1 → rank N-1"]
    end
    subgraph Opt["优化器状态  每卡只存自己 shard"]
        O0["m0  v0  Adam 矩  仅 shard 0"]
        O1["m1  v1  仅 shard 1"]
        On["mn  vn  仅 shard N-1"]
    end
    subgraph Update["参数更新后 all-gather 同步"]
        U0["更新 P0"]
        U1["更新 P1"]
        Un["更新 Pn"]
        Gather["all-gather  全 rank 同步新 P"]
    end

    Param --> Grad
    Grad --> Opt
    Opt --> Update

    style Param fill:#e3f2fd
    style Grad fill:#fff4e1
    style Opt fill:#e8f5e9
    style Update fill:#fce4ec
```

> 图 1：DistributedOptimizer 分片方案。参数 P 按行切分到 DP 各 rank；反向后梯度 reduce-scatter（而非 all-reduce），每卡只拿到自己 shard 的梯度；优化器状态（Adam 的 m/v 矩）只为本 shard 维护；更新后 all-gather 把新 P 同步给全 rank。通信量与 DDP 相同（一次 reduce-scatter + 一次 all-gather = 2N），但优化器状态显存从 N× 降到 1×。参考 [docs/images/distrib_optimizer/sharding_scheme.png](file:///workspace/docs/images/distrib_optimizer/sharding_scheme.png) 与 `data_flow.png`。

### 4.2 ParamLayout

[param_layout.py](file:///workspace/megatron/core/optimizer/param_layout.py) 的 `ParamLayout` 描述参数在多维并行下的逻辑布局：哪个维度是 TP、哪个是 DP、哪个是 EP。DistributedOptimizer 据此决定如何分片。

## 五、Layer-wise 优化器

[layer_wise_optimizer.py](file:///workspace/megatron/core/optimizer/layer_wise_optimizer.py) 的 `LayerWiseOptimizer` 把不同层交给不同优化器实例（如 attention 用 Adam、MLP 用 Muon），通过 `ParamGroupOverride` 配置。每层独立 step，可重叠通信与计算。

```mermaid
graph LR
    subgraph Model["模型层"]
        L0["Layer 0"]
        L1["Layer 1"]
        Ln["Layer n"]
    end
    subgraph OptGroups["优化器组  per layer"]
        O0["Adam  Layer 0"]
        O1["Muon  Layer 1"]
        On["Adam  Layer n"]
    end
    subgraph Comm["通信与计算重叠"]
        Step0["step Layer 0"]
        Step1["step Layer 1  与 Layer 0 通信重叠"]
        StepN["step Layer n"]
    end

    L0 --> O0
    L1 --> O1
    Ln --> On
    O0 --> Step0
    O1 --> Step1
    On --> StepN

    style Model fill:#e3f2fd
    style OptGroups fill:#fff4e1
    style Comm fill:#e8f5e9
```

> 图 2：Layer-wise 优化器数据流。每层可绑定不同优化器，step 时按层流水，让上一层的通信与下一层的计算重叠。

## 六、新兴优化器：Muon

[muon.py](file:///workspace/megatron/core/optimizer/muon.py) + [emerging_optimizers.py](file:///workspace/megatron/core/optimizer/emerging_optimizers.py) 实现 Muon 优化器（2026 新增）。Muon 用矩阵正交化后的动量更新，对 2D 参数（权重矩阵）效果优于 Adam。通过 `EmergingOptimizer` 接口接入，可与其他优化器混用（如 Layer-wise 配置 MLP 用 Muon、其他用 Adam）。需要外部库 [Emerging-Optimizers](https://github.com/NVIDIA-NeMo/Emerging-Optimizers)。

## 七、梯度裁剪与 QK clip

- [clip_grads.py](file:///workspace/megatron/core/optimizer/clip_grads.py)：跨 rank 同步计算全局 grad norm 后裁剪。FP16/BF16 下先 unscale 再裁剪
- [qk_clip.py](file:///workspace/megatron/core/optimizer/qk_clip.py)：`qk_clip_global_norm` 防止 attention 的 Q/K 矩阵数值爆炸（某些训练不稳定场景需要）

## 八、distributed/ 模块一览

| 文件 | 作用 | 关键类 |
|---|---|---|
| [data_parallel_base.py](file:///workspace/megatron/core/distributed/data_parallel_base.py) | DP 基类 | `DataParallelBase` |
| [distributed_data_parallel.py](file:///workspace/megatron/core/distributed/distributed_data_parallel.py) | DDP 主实现 | `DistributedDataParallel` |
| [distributed_data_parallel_config.py](file:///workspace/megatron/core/distributed/distributed_data_parallel_config.py) | DDP 配置 | `DistributedDataParallelConfig` |
| [param_and_grad_buffer.py](file:///workspace/megatron/core/distributed/param_and_grad_buffer.py) | 参数/梯度缓冲 | `ParamAndGradBuffer` |
| [finalize_model_grads.py](file:///workspace/megatron/core/distributed/finalize_model_grads.py) | 跨并行同步梯度 | `finalize_model_grads` |
| [reduce_scatter_with_fp32_accumulation.py](file:///workspace/megatron/core/distributed/reduce_scatter_with_fp32_accumulation.py) | FP32 累加的 reduce-scatter | — |
| [torch_fully_sharded_data_parallel.py](file:///workspace/megatron/core/distributed/torch_fully_sharded_data_parallel.py) | PyTorch 原生 FSDP 包装 | `TorchFullyShardedDataParallel` |
| [torch_fully_sharded_data_parallel_config.py](file:///workspace/megatron/core/distributed/torch_fully_sharded_data_parallel_config.py) | 配置 | `TorchFullyShardedDataParallelConfig` |

## 九、DDP 实现

[distributed_data_parallel.py](file:///workspace/megatron/core/distributed/distributed_data_parallel.py) 的 `DistributedDataParallel`（DDP）是 Megatron 原生 DDP：

- 把模型参数注册到 `ParamAndGradBuffer`（连续存储，便于 fused 通信）
- 反向后用 `finalize_model_grads` 跨 DP all-reduce 梯度
- 支持 `overlap_grad_reduce`：梯度计算与 reduce 重叠
- 支持 `overlap_param_gather`（与 DistributedOptimizer 配合）：参数 gather 与计算重叠
- 支持 FP16/BF16 梯度累加

### ParamAndGradBuffer

[param_and_grad_buffer.py](file:///workspace/megatron/core/distributed/param_and_grad_buffer.py) 把分散的参数张量打包成连续 buffer，让 NCCL 一次通信多个张量（fused all-reduce），减少 latency。

## 十、FSDP 实现

[distributed/fsdp/](file:///workspace/megatron/core/distributed/fsdp) 是 Megatron 原生 FSDP（区别于 PyTorch 内置）：

| 文件 | 作用 |
|---|---|
| `experimental/dbuffer.py` | Double buffer，gather 与计算重叠 |
| `fully_shard.py` | 核心 shard 逻辑 |
| `layout.py` | 参数布局 |
| `placement.py` | 分片放置策略 |
| `parameter_group.py` | 参数分组 |
| `mcore_fsdp_adapter.py` | 适配 mcore 模型 |
| `mixed_sharding.py` | 混合分片（部分 FSDP + 部分 DDP） |
| `uneven_sharding.py` | 不均匀分片 |
| `sharded_quantization.py` | 分片量化（FP8/FP4） |
| `quantized_param_gather.py` | 量化参数 gather |

参考 [docs/images/megatron_fsdp/](file:///workspace/docs/images/megatron_fsdp) 12 张图，特别是 `DDP_vs_FSDP.png`、`hfsdp.png`、`fsdp_double_buffer.png`、`fsdp_streams.png`、`mixed_sharding.png`、`sharded_quantization.png`、`zero3_model_state.png`。

## 十一、梯度同步回调链

`ModelParallelConfig` 暴露四个回调钩子，让 DDP/FSDP 把同步逻辑注入到模型 forward/backward 中：

```mermaid
graph LR
    subgraph Hook["ModelParallelConfig 回调钩子"]
        GSF["grad_sync_func  梯度同步"]
        PSF["param_sync_func  参数 gather"]
        MGSF["moe_grad_sync_func  MoE 梯度同步"]
        MTPSF["mtp_grad_sync_func  MTP 梯度同步"]
    end
    subgraph Impl["实现方"]
        DDP["DistributedDataParallel"]
        FSDP["megatron_FSDP"]
        DOpt["DistributedOptimizer"]
    end
    subgraph CallSite["调用方  transformer 层"]
        Attn["SelfAttention  forward"]
        MoEL["MoELayer  forward"]
        MTP["MTP block  forward"]
    end

    DDP --> GSF
    DDP --> PSF
    FSDP --> GSF
    FSDP --> PSF
    DOpt --> PSF
    DDP --> MGSF
    DDP --> MTPSF

    GSF --> Attn
    PSF --> Attn
    MGSF --> MoEL
    MTPSF --> MTP

    style Hook fill:#fff4e1
    style Impl fill:#e3f2fd
    style CallSite fill:#fce4ec
```

> 图 3：梯度同步回调注入点。`grad_sync_func` / `param_sync_func` 等是 `ModelParallelConfig` 上的回调字段，由 DDP/FSDP/DistributedOptimizer 在初始化时设置；transformer 层在 forward 中调用这些回调完成参数 gather 与梯度同步。MoE 与 MTP 因并行拓扑不同（涉及 EP），有独立回调。这种设计让 transformer 层不直接依赖 DDP/FSDP 实现，只通过回调契约协作。

## 十二、finalize_model_grads

[finalize_model_grads.py](file:///workspace/megatron/core/distributed/finalize_model_grads.py) 的 `finalize_model_grads(model, pg_collection, ...)` 在 `train_step` 的 backward 后、optimizer.step 前调用，负责：

1. 把所有 DP 子组的梯度做最后同步（含 TP/PP/CP/EP 各维度）
2. 处理 embedding 最后一层的梯度（PP 末端）
3. 若启用 `overlap_grad_reduce`，等待异步 reduce 完成
4. 把 FP16/BF16 梯度 unscale 到 FP32

这是 `train_step` 数据流中反向与优化器步之间的关键衔接点。

## 十三、CPU 卸载

[cpu_offloading/hybrid_optimizer.py](file:///workspace/megatron/core/optimizer/cpu_offloading/hybrid_optimizer.py) 的 `HybridOptimizer` 把优化器状态卸到 CPU 内存，GPU 只在前向/反向时持有参数。配合 `optimizer_cpu_offload` 用户指南使用（见 [docs/user-guide/features/optimizer_cpu_offload.md](file:///workspace/docs/user-guide/features/optimizer_cpu_offload.md)）。适合显存紧张的大模型训练。

## 十四、优化器 CUDA Graph

[optimizer_cuda_graph.py](file:///workspace/megatron/core/optimizer/optimizer_cuda_graph.py) 的 `OptimizerCudaGraph` 捕获优化器 step（ AdamW 的 m/v 更新 + 参数更新）为 CUDA Graph，消除逐参数 kernel launch 开销。对小参数众多的模型显著。

## 十五、小结

`optimizer/` 与 `distributed/` 通过回调钩子解耦：优化器专注参数更新（含 ZeRO-2 分片、Layer-wise、Muon、CPU 卸载、CUDA Graph），DDP/FSDP 专注梯度同步（含 fused buffer、overlap、FP32 累加）。`finalize_model_grads` 是反向与优化器步之间的衔接。下一篇 [06-Data-Checkpoint.md](file:///workspace/ReadCode/06-Data-Checkpoint.md) 将深入数据流水线、分词器与检查点系统。
