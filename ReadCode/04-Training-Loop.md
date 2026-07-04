# 04 - 训练循环与初始化

> 本篇深入 `megatron/training/` 的训练循环、初始化、参数解析、容错三件套。阅读前置：[03-Transformer-Core.md](file:///workspace/ReadCode/03-Transformer-Core.md)。

## 一、概述

`megatron/training/` 是位于 mcore 之上、用户脚本之下的训练循环层。核心入口 `pretrain(...)`（[training.py](file:///workspace/megatron/training/training.py)）编排了「初始化 → 构建 model/optimizer/dataloader → 训练循环 → 周期 eval + checkpoint」的全过程。本篇回答：

1. 用户脚本如何进入 `pretrain`？
2. `initialize_megatron` 做了哪些启动期工作？
3. 单次 train step 的数据流是什么？
4. 容错三件套（rerun / inprocess restart / async checkpoint）如何协作？

## 二、入口流程

每个 `pretrain_*.py` 的 `__main__` 段遵循统一骨架：

```mermaid
graph TB
    Main["__main__"]
    Parse["parse_and_validate_args  arguments.py"]
    CfgFromArgs["gpt_config_from_args  或 hybrid_config_from_args"]
    Container["pretrain_cfg_container_from_args  构建 PretrainConfigContainer"]
    MaybeRestart{"inprocess_restart 启用?"}
    Wrap["maybe_wrap_for_inprocess_restart  pretrain "]
    Pre["pretrain  container  datasets_provider  ModelType  forward_step  model_provider  ..."]

    Main --> Parse
    Parse --> CfgFromArgs
    CfgFromArgs --> Container
    Container --> MaybeRestart
    MaybeRestart -->|是| Wrap
    MaybeRestart -->|否| Pre
    Wrap --> Pre

    style Main fill:#e1f5ff
    style Pre fill:#fff4e1
```

> 图 1：用户脚本到 `pretrain` 的入口流程。`parse_and_validate_args` 解析+校验 CLI；`*_config_from_args` 把 args 转成 `TransformerConfig`（或 `MLATransformerConfig`）；`pretrain_cfg_container_from_args` 打包出 `PretrainConfigContainer`（含 scheduler/training/validation/rng/logger/checkpoint/profiler 子配置）。若启用进程内重启，`pretrain` 会被 `maybe_wrap_for_inprocess_restart` 包裹，故障时可重新进入。

## 三、initialize_megatron

[initialize.py](file:///workspace/megatron/training/initialize.py#L42-L50) 的 `initialize_megatron(...)` 在 `pretrain` 开头被调用，负责所有启动期工作：

```mermaid
graph TB
    Start["initialize_megatron  args  extra_args_provider  ..."]
    Dist["torch.distributed.init_process_group"]
    Seeds["设置 Python  NumPy  PyTorch seed"]
    MPU["mpu.initialize_model_parallel  构造所有进程组"]
    Tok["build_tokenizer"]
    Fused["import_fused_buffers  fused softmax  layer norm 等"]
    BI["enable_batch_invariant_mode  可选"]
    Rerun["initialize_rerun_state_machine"]
    Async["init_persistent_async_worker  异步检查点"]
    FT["FT 集成  fault tolerance"]
    Done["返回  进入构建模型阶段"]

    Start --> Dist
    Dist --> Seeds
    Seeds --> MPU
    MPU --> Tok
    Tok --> Fused
    Fused --> BI
    BI --> Rerun
    Rerun --> Async
    Async --> FT
    FT --> Done

    style Start fill:#e1f5ff
    style Done fill:#fff4e1
```

> 图 2：`initialize_megatron` 步骤流。关键步骤：① `torch.distributed.init_process_group` 初始化 NCCL/Gloo 后端；② 设置三类 seed 保证可复现；③ `mpu.initialize_model_parallel` 构造 TP/PP/DP/CP/EP 全部进程组（详见 [02-Parallelism-Core.md 图 4](file:///workspace/ReadCode/02-Parallelism-Core.md)）；④ 构建 tokenizer；⑤ 导入 fused kernel；⑥ 可选启用 batch-invariant 模式（用于数值对齐调试）；⑦ 初始化 rerun 状态机；⑧ 启动 persistent async worker；⑨ FT 集成。

## 四、pretrain 主循环

[training.py](file:///workspace/megatron/training/training.py) 的 `pretrain(...)` 大致结构（伪代码）：

```python
def pretrain(container, datasets_provider, model_provider_func,
             model_type, forward_step, ...):
    # 1. 启动期
    initialize_megatron(...)             # 见上节
    args = get_args()
    timers = get_timers()

    # 2. 构建模型 + 优化器 + scheduler + dataloader
    model = setup_model(model_provider_func, container)
    optimizer, opt_param_sched = setup_optimizer(model, container)
    train_data_iterator, valid_data_iterator, test_data_iterator = \
        build_train_valid_test_data_iterators(...)

    # 3. 恢复检查点（若提供）
    if args.load:
        load_checkpoint(model, optimizer, opt_param_sched, ...)

    # 4. 训练循环
    while iteration < args.train_iters:
        train_step(forward_step, train_data_iterator, model, optimizer, ...)
        if iteration % eval_iters == 0:
            evaluate_and_print_results(forward_step, valid_data_iterator, model)
        if iteration % save_iters == 0:
            save_checkpoint(iteration, model, optimizer, opt_param_sched, ...)

    # 5. 收尾
    maybe_finalize_async_save()
```

### 4.1 pretrain 主循环时序

```mermaid
sequenceDiagram
    autonumber
    participant U as User Script
    participant P as pretrain  training.py
    participant I as initialize_megatron
    participant M as setup_model
    participant O as setup_optimizer
    participant D as build_data_iterators
    participant TS as train_step
    participant Ck as save_checkpoint

    U->>P: pretrain  container  forward_step  model_provider  ...
    P->>I: initialize_megatron  args
    I-->>P: ready
    P->>M: setup_model  model_provider
    M-->>P: model  DDP FSDP wrap
    P->>O: setup_optimizer  model
    O-->>P: optimizer  scheduler
    P->>D: build_train_valid_test_data_iterators
    D-->>P: iterators
    P->>Ck: load_checkpoint  若 args.load
    loop 训练循环
        P->>TS: train_step  forward_step  data  model  optimizer
        TS-->>P: loss  grad  step
        alt eval interval
            P->>TS: evaluate_and_print_results
        end
        alt save interval
            P->>Ck: save_checkpoint  iteration  model  optimizer
        end
    end
    P-->>U: 训练完成
```

> 图 3：`pretrain` 主循环时序图。用户脚本一次性调用 `pretrain`，内部完成初始化、模型构建、优化器构建、数据迭代器构建、可选检查点恢复，然后进入循环：每迭代执行 `train_step`，按间隔做 eval 与 save_checkpoint。

### 4.2 train_step 数据流

单次 `train_step` 的数据流（简化）：

```mermaid
graph LR
    Data["data_iterator.next  batch"]
    Fwd["forward_step  用户注入"]
    Loss["loss_func  用户注入  含 rerun 校验"]
    Back["backward  torch.autograd"]
    Final["finalize_model_grads  跨并行同步梯度"]
    Clip["clip_grads"]
    Step["optimizer.step  含 distributed optimizer"]
    Sched["opt_param_sched.step  LR/WD"]
    Next["num_microbatches 更新"]

    Data --> Fwd
    Fwd --> Loss
    Loss --> Back
    Back --> Final
    Final --> Clip
    Clip --> Step
    Step --> Sched
    Sched --> Next

    style Fwd fill:#fff4e1
    style Loss fill:#fff4e1
    style Step fill:#e3f2fd
```

> 图 4：单次 train step 数据流。`forward_step` 与 `loss_func` 是用户脚本注入的两个钩子。`forward_step` 负责从 batch 取数据、走模型 forward 得到 logits；`loss_func` 计算损失并做 NaN/spiky 校验（rerun 状态机）。反向后 `finalize_model_grads` 跨并行维度同步梯度，clip 后 optimizer 步进，scheduler 更新 LR/WD，最后更新 microbatch 计数。

### 4.3 microbatch 调度

[core/num_microbatches_calculator.py](file:///workspace/megatron/core/num_microbatches_calculator.py) 维护全局 microbatch 状态：

- `init_num_microbatches_calculator(args)` 启动期初始化
- `get_num_microbatches()` 返回当前 step 的 microbatch 数
- `update_num_microbatches(count)` 动态更新
- 支持常量与 step-batchsize 调度（替代已弃用的 `rampup_batch_size`）

### 4.4 LR/WD 调度

[core/optimizer_param_scheduler.py](file:///workspace/megatron/core/optimizer_param_scheduler.py) 的 `OptimizerParamScheduler`：

- 支持 LR/WD 的 warmup + decay
- `ParamGroupOverride` 允许 per-param-group 覆盖（含 muon 等 per-param 优化器）
- `get_canonical_lr_for_logging` 提供日志用的标准 LR

## 五、参数解析与配置容器

### 5.1 arguments.py

[arguments.py](file:///workspace/megatron/training/arguments.py) 提供：

- `add_megatron_arguments(parser)`：注册所有 CLI 参数（按 `_add_*_args` 分组：network/regularization/mixed_precision/optimizer/parallelism/checkpointing/logging/...）
- `parse_and_validate_args(args, extra_args_provider)`：解析 + 校验
- `core_transformer_config_from_args(args)`：从 args 构建默认 `TransformerConfig`

### 5.2 argument_utils.py

[argument_utils.py](file:///workspace/megatron/training/argument_utils.py) 提供：

- `ArgumentGroupFactory`：类型化的参数分组工厂
- `gpt_config_from_args(args)` / `hybrid_config_from_args(args)`：构建模型专用 config
- `pretrain_cfg_container_from_args(args)`：构建 `PretrainConfigContainer`（含 SchedulerConfig / TrainingConfig / ValidationConfig / RNGConfig / LoggerConfig / CheckpointConfig / ProfilerConfig 等子配置）

### 5.3 yaml_arguments.py

[yaml_arguments.py](file:///workspace/megatron/training/yaml_arguments.py) 支持 YAML 配置：

- `core_transformer_config_from_yaml(args, section)`：从 YAML 段构建 config
- 环境变量替换：`env_pattern` 正则匹配 `${ENV_VAR}` 并替换

## 六、global_vars 单例访问器

[global_vars.py](file:///workspace/megatron/training/global_vars.py) 维护一组全局单例：

| 访问器 | 返回 | 说明 |
|---|---|---|
| `get_args()` / `set_global_variables` | 全局 args namespace | 启动期 `parse_and_validate_args` 后 set |
| `get_tokenizer()` | tokenizer 实例 | `initialize_megatron` 后可用 |
| `get_timers()` | `Timers` 实例 | 跨模块共享计时 |
| `get_tensorboard_writer()` | TB writer | 可选 |
| `get_wandb_writer()` | W&B writer | 可选 |
| `get_one_logger()` | one-logger | 可选 |
| `get_adlr_autoresume()` | autoresume 句柄 | 可选 |
| `get_energy_monitor()` | `EnergyMonitor` | 可选 |
| `get_signal_handler()` | signal handler | 可选 |
| `destroy_global_state()` | — | 清理（测试/重启用） |

## 七、容错三件套

### 7.1 Rerun 状态机

[core/rerun_state_machine.py](file:///workspace/megatron/core/rerun_state_machine.py) 是实验性 alpha 特性，用于 NaN/spiky loss 归因：

- `RerunStateMachine`：主状态机
- `RerunMode`：模式枚举
- `RerunDiagnostic`：诊断结果
- `RerunErrorInjector`：错误注入器（调试用）
- `validate_result(result, rejection_func, ...)`：在 `loss_func` 中校验输出
- 退出码：`EXIT_CODE_RESUME_TO_DISAMBIGUATE=16`、`EXIT_CODE_FAILED_ON_RESULT_VALIDATION=17`

工作流：当 loss 出现 NaN/spike 时，rerun 状态机会标记可疑 microbatch，下一迭代重跑以归因。如果确认是数据/数值问题，退出码 17；如果需要 resume 消歧，退出码 16。

### 7.2 进程内重启

[inprocess_restart.py](file:///workspace/megatron/training/inprocess_restart.py) 的 `maybe_wrap_for_inprocess_restart(pretrain)` 包装 `pretrain` 函数：

- 基于 `nvidia_resiliency_ext.inprocess`
- 故障时不退出 Python 进程，重新进入 `pretrain`
- `destroy_state()` 清理状态
- topology-tree rank 分配

### 7.3 异步检查点

[async_utils.py](file:///workspace/megatron/training/async_utils.py) 的 `AsyncCallsQueue` 管理异步 save：

- `AsyncRequest`：封装一次异步 save 请求
- `schedule_async_save(requests)`：调度
- `get_save_and_finalize_callbacks(...)`：获取完成回调
- `init_persistent_async_worker()`：启动持久 worker
- 失败回退到 nvrx 或 filesystem async saver（见 [dist_checkpointing/strategies/](file:///workspace/megatron/core/dist_checkpointing/strategies)）

### 7.4 三件套协作

```mermaid
graph TB
    Train["训练循环  training.py"]
    Loss["loss_func  含 rerun validate_result"]
    Rerun["RerunStateMachine"]
    Save["save_checkpoint"]
    Async["AsyncCallsQueue"]
    Restart["inprocess_restart 包装"]

    Train --> Loss
    Loss -->|NaN spike| Rerun
    Rerun -->|确认失败| Restart
    Rerun -->|消歧| Train
    Train -->|save interval| Save
    Save --> Async
    Async -->|不阻塞| Train
    Restart -->|重新进入| Train

    style Train fill:#e1f5ff
    style Rerun fill:#fff4e1
    style Async fill:#e8f5e9
    style Restart fill:#fce4ec
```

> 图 5：容错三件套协作图。`loss_func` 内部用 `validate_result` 调 rerun 状态机；rerun 确认失败时触发 inprocess_restart 重新进入 `pretrain`；save_checkpoint 走 AsyncCallsQueue 异步执行不阻塞训练循环。三者共同保证长时训练的可靠性。

## 八、显存估算

[theoretical_memory_usage.py](file:///workspace/megatron/training/theoretical_memory_usage.py) 的 `compute_weight_and_optimizer_memory(args)` 提供显存解析估算：

- 权重显存：`num_layers × hidden_size² × dtype_size`
- 优化器状态：DistributedOptimizer 下按 DP 分片
- 梯度：DDP 全量 / FSDP 分片
- attention、GQA、MoE、shared experts、gated MLP 各自的修正项

用于启动期校验 `args` 配置是否合理，避免运行期 OOM。

## 九、CUDA Graph 整迭代捕获

[core/full_cuda_graph.py](file:///workspace/megatron/core/full_cuda_graph.py) 的 `FullCudaGraphWrapper` 在 `training.py` 中按需启用：

- 进程级单例 `_shared_graph_pool` 与 `_shared_capture_stream`
- 捕获整个 train step（前向+反向+优化器）
- 消除 kernel launch 开销（小 batch / 小模型场景显著）
- 需要每 step 输入形状固定

## 十、信号处理与日志

- [dist_signal_handler.py](file:///workspace/megatron/training/dist_signal_handler.py)：`DistributedSignalHandler` 跨 rank 一致处理 SIGTERM/SIGINT，all-gather items 后选 device 退出
- [log_handler.py](file:///workspace/megatron/training/log_handler.py)：`CustomHandler(StreamHandler)` 过滤黑名单模块（如 `torch.distributed`）的日志
- [wandb_utils.py](file:///workspace/megatron/training/wandb_utils.py)：W&B artifact 跟踪 `on_save_checkpoint_start/success`

## 十一、小结

`megatron/training/` 把训练流程拆为「初始化 → 构建 → 循环 → 容错」四段。`initialize_megatron` 一次性构造所有进程组、tokenizer、fused kernel、rerun 状态机、async worker；`pretrain` 主循环以 `train_step` 为单位调度 forward/loss/backward/opt step；容错三件套（rerun 状态机 + inprocess restart + async checkpoint）保证长时训练可靠性。下一篇 [05-Optimizer-Distributed.md](file:///workspace/ReadCode/05-Optimizer-Distributed.md) 将深入优化器与分布式参数同步。
