# 06 - 数据流水线、分词器与检查点

> 本篇深入 `megatron/core/datasets/`、`megatron/core/tokenizers/`、`megatron/core/dist_checkpointing/` 与 `tools/checkpoint/`。阅读前置：[05-Optimizer-Distributed.md](file:///workspace/ReadCode/05-Optimizer-Distributed.md)。

## 一、概述

数据、分词、检查点三者共同构成训练的「输入-持久化」闭环：

- **datasets/**：从 IndexedDataset（mmap 二进制）到 BlendedDataset（多数据集混合），按 DP/CP 切分
- **tokenizers/**：树状结构，text/vision 两大分支，按 model → library → parser 三层组合
- **dist_checkpointing/**：基于 `ShardedTensor` 的分布式检查点，支持多种 strategy（async/fully_parallel/torch）
- **tools/checkpoint/**：多进程 loader/saver 流水线，用于 Megatron ↔ HuggingFace 等格式互转

## 二、datasets/ 模块一览

| 文件 | 作用 | 关键类 |
|---|---|---|
| [megatron_dataset.py](file:///workspace/megatron/core/datasets/megatron_dataset.py) | 数据集基类 | `MegatronDataset`（抽象） |
| [blended_dataset.py](file:///workspace/megatron/core/datasets/blended_dataset.py) | 多数据集混合 | `BlendedDataset` |
| [blended_megatron_dataset_builder.py](file:///workspace/megatron/core/datasets/blended_megatron_dataset_builder.py) | 构建器 | `BlendedMegatronDatasetBuilder` |
| [blended_megatron_dataset_config.py](file:///workspace/megatron/core/datasets/blended_megatron_dataset_config.py) | 配置 | `BlendedMegatronDatasetConfig` |
| [gpt_dataset.py](file:///workspace/megatron/core/datasets/gpt_dataset.py) | GPT 数据集 | `GPTDataset`, `GPTDatasetConfig`, `MockGPTDataset` |
| [bert_dataset.py](file:///workspace/megatron/core/datasets/bert_dataset.py) | BERT 数据集 | `BERTDataset` |
| [t5_dataset.py](file:///workspace/megatron/core/datasets/t5_dataset.py) | T5 数据集 | `T5Dataset` |
| [multimodal_dataset.py](file:///workspace/megatron/core/datasets/multimodal_dataset.py) | 多模态数据集 | `MultimodalDataset` |
| [masked_dataset.py](file:///workspace/megatron/core/datasets/masked_dataset.py) | mask 数据集基类 | `MaskedDataset` |
| [indexed_dataset.py](file:///workspace/megatron/core/datasets/indexed_dataset.py) | IndexedDataset 二进制格式 | `IndexedDataset`, `IndexedDatasetBuilder` |
| [helpers.cpp](file:///workspace/megatron/core/datasets/helpers.cpp) / [helpers.py](file:///workspace/megatron/core/datasets/helpers.py) | C++ 加速 helper | `build_sample_idx` 等 |
| [data_schedule.py](file:///workspace/megatron/core/datasets/data_schedule.py) | 数据调度 | `HybridCPDataLoaderWrapper` |
| [object_storage_utils.py](file:///workspace/megatron/core/datasets/object_storage_utils.py) / [utils_s3.py](file:///workspace/megatron/core/datasets/utils_s3.py) | S3/对象存储 | — |

## 三、数据集构建管线

```mermaid
graph LR
    Path["数据路径  blend  weights"]
    Indexed["IndexedDataset  mmap 二进制  helpers.cpp 加速"]
    Config["GPTDatasetConfig  seq_length  seed  ..."]
    Single["GPTDataset  单数据集"]
    Blend["BlendedDataset  按 weights 混合"]
    Builder["BlendedMegatronDatasetBuilder  按 DP CP 切分"]
    Loader["DataLoader  HybridCPDataLoaderWrapper"]
    Batch["batch  tokens  position_ids  ..."]

    Path --> Indexed
    Indexed --> Config
    Config --> Single
    Single --> Blend
    Blend --> Builder
    Builder --> Loader
    Loader --> Batch

    style Indexed fill:#fff4e1
    style Blend fill:#e3f2fd
    style Builder fill:#fce4ec
```

> 图 1：数据集构建管线。原始文本先离线预处理为 IndexedDataset（mmap 二进制格式，由 `helpers.cpp` 加速索引构建）；运行期由 `GPTDatasetConfig` 包装为 `GPTDataset`；多个 `GPTDataset` 按 weights 混合为 `BlendedDataset`；`BlendedMegatronDatasetBuilder` 按 DP/CP 维度切分；最终经 `HybridCPDataLoaderWrapper` 调度为 batch。

## 四、IndexedDataset 格式

[indexed_dataset.py](file:///workspace/megatron/core/datasets/indexed_dataset.py) 实现的高效二进制格式：

- **mmap 读取**：大文件无需全加载到内存
- **document 索引**：`doc_idx` 数组记录每篇文档的 token 起止
- **sample 索引**：`sample_idx` 数组记录每个训练 sample 的 token 起止（含 stride）
- **C++ 加速**：[helpers.cpp](file:///workspace/megatron/core/datasets/helpers.cpp) 的 `build_sample_idx` 在预处理期构建 sample 索引，比纯 Python 快数倍

预处理工具在 `tools/preprocess_data.py`（不在本仓库核心路径，见 [docs/user-guide/data-preparation.md](file:///workspace/docs/user-guide/data-preparation.md)）。

## 五、HybridCPDataLoaderWrapper

[data_schedule.py](file:///workspace/megatron/core/datasets/data_schedule.py) 的 `HybridCPDataLoaderWrapper` 是 CP 模式的数据调度核心：

- 变长样本按 `max_seqlen_per_dp_cp_rank` 分配到各 CP rank
- 与 `hybrid_context_parallel` 配合实现负载均衡
- 处理 CP 切分后的 boundary（避免样本被切断）

## 六、training/datasets/

[megatron/training/datasets/](file:///workspace/megatron/training/datasets) 提供训练专用的数据集变体：

- `data_samplers`：`MegatronPretrainingSampler`、`MegatronPretrainingRandomSampler`
- [fim_dataset.py](file:///workspace/megatron/training/datasets/fim_dataset.py)：Fill-in-the-Middle（FIM）数据集，用于代码补全训练
- [sft_dataset.py](file:///workspace/megatron/training/datasets/sft_dataset.py)：SFT 数据集，用于监督微调

## 七、tokenizers/ 树状结构

```mermaid
classDiagram
    class AbstractTokenizer {
        +text_to_token(text)
        +token_to_text(tokens)
        +tokenize(prompt)
        +detokenize(tokens)
        +property eod
        +property vocab_size
    }
    class BaseTokenizer {
        +AbstractTokenizer tokenizer
    }
    class MegatronTokenizer
    class TextTokenizer {
        +AbstractTokenizer text
    }
    class VisionTokenizer {
        +AbstractTokenizer vision
    }
    class GPTTokenizer
    class BERTTokenizer
    class T5Tokenizer
    class MambaTokenizer
    class DefaultTokenizer
    class HuggingFaceTokenizer
    class SentencePieceTokenizer
    class TiktokenTokenizer
    class ByteLevelTokenizer
    class MegatronHfTokenizer
    class SFTTokenizer
    class NullTokenizer

    BaseTokenizer <|-- MegatronTokenizer
    MegatronTokenizer <|-- TextTokenizer
    MegatronTokenizer <|-- VisionTokenizer
    TextTokenizer --> GPTTokenizer
    TextTokenizer --> BERTTokenizer
    TextTokenizer --> T5Tokenizer
    TextTokenizer --> MambaTokenizer
    TextTokenizer --> DefaultTokenizer
    GPTTokenizer --> HuggingFaceTokenizer
    GPTTokenizer --> SentencePieceTokenizer
    GPTTokenizer --> TiktokenTokenizer
    GPTTokenizer --> ByteLevelTokenizer
    GPTTokenizer --> MegatronHfTokenizer
    GPTTokenizer --> SFTTokenizer
    GPTTokenizer --> NullTokenizer
```

> 图 2：分词器继承树。`AbstractTokenizer` 是顶层接口（`tokenize`/`detokenize`/`eod`/`vocab_size`）；`MegatronTokenizer` 包装 `AbstractTokenizer` 提供 mcore 兼容接口；`TextTokenizer` / `VisionTokenizer` 分别对应文本与视觉分词器。文本分支下 `GPTTokenizer` / `BERTTokenizer` / `T5Tokenizer` / `MambaTokenizer` 是模型专用变体，再下分 `HuggingFaceTokenizer` / `SentencePieceTokenizer` / `TiktokenTokenizer` / `ByteLevelTokenizer` 等库实现。

### 7.1 model → library → parser 三层

- **model 层**（`text/models/`）：按模型类型选（gpt/bert/t5/mamba/default）
- **library 层**（`text/libraries/`）：按底层库选（hf/sentencepiece/tiktoken/bytelevel/megatron_hf/sft/null）
- **parser 层**（`text/parsers/`）：推理时的特殊解析器（`deepseek_r1_reasoning_parser` / `qwen3_coder_tool_parser`，用于 reasoning/tool-use 场景）

### 7.2 build_tokenizer

[tokenizers/utils/build_tokenizer.py](file:///workspace/megatron/core/tokenizers/utils/build_tokenizer.py) 的 `build_tokenizer(args)` 根据 `args.tokenizer_type` 构造合适的 tokenizer，存到 `global_vars`。

## 八、dist_checkpointing/ 模块一览

| 文件 | 作用 | 关键类 |
|---|---|---|
| [mapping.py](file:///workspace/megatron/core/dist_checkpointing/mapping.py) | 分片对象映射 | `ShardedTensor`, `ShardedObject`, `ShardedStateDict` |
| [core.py](file:///workspace/megatron/core/dist_checkpointing/core.py) | 核心 save/load 入口 | `save`, `load`, `load_async` |
| [serialization.py](file:///workspace/megatron/core/dist_checkpointing/serialization.py) | 序列化 | — |
| [optimizer.py](file:///workspace/megatron/core/dist_checkpointing/optimizer.py) | 优化器状态分片 | `make_optim_state_dict_sharded` |
| [validation.py](file:///workspace/megatron/core/dist_checkpointing/validation.py) | 校验 | — |
| [tensor_aware_state_dict.py](file:///workspace/megatron/core/dist_checkpointing/tensor_aware_state_dict.py) | tensor-aware state dict | — |
| [dict_utils.py](file:///workspace/megatron/core/dist_checkpointing/dict_utils.py) | dict 工具 | — |
| [strategies/](file:///workspace/megatron/core/dist_checkpointing/strategies) | 保存策略 | async / filesystem_async / fully_parallel / torch / cached_metadata_filesystem_reader / nvrx |

## 九、ShardedTensor 模型

[mapping.py](file:///workspace/megatron/core/dist_checkpointing/mapping.py) 的核心抽象：

- **`ShardedTensor`**：描述一个全局 tensor 如何被切分到各 rank。包含 `local_shape`、`global_shape`、`global_offset`、`local_data`、`axis_fragmentations` 等
- **`ShardedObject`**：非 tensor 对象的分片（如 config dict）
- **`ShardedStateDict`**：树状的 ShardedTensor/ShardedObject 集合

### 9.1 分片与重组

```mermaid
graph LR
    subgraph Save["保存  save"]
        Model["模型 state_dict"]
        ST["ShardedTensor  每 rank 描述自己的分片"]
        Write["策略  filesystem  async  fully_parallel"]
        Disc["磁盘  每 rank 写自己的 shard"]
    end
    subgraph Load["加载  load"]
        Read["策略  cached_metadata_filesystem_reader"]
        Recon["ShardedTensor  重建全局视图"]
        Restore["模型 state_dict  按需 gather 或就地加载"]
    end

    Model --> ST
    ST --> Write
    Write --> Disc
    Disc --> Read
    Read --> Recon
    Recon --> Restore

    style ST fill:#fff4e1
    style Disc fill:#e3f2fd
    style Recon fill:#fce4ec
```

> 图 3：分布式检查点 ShardedTensor 分片与重组。保存时每 rank 把自己的参数/优化器状态包装为 ShardedTensor（含全局位置信息），按选定的 strategy 写盘；加载时反向——读取 metadata 重建全局视图，再按新拓扑（可不同于保存时）就地把对应 shard 载入。这种设计支持「不同并行度间加载检查点」（如 TP=8 保存，TP=4 加载）。

### 9.2 strategy 选择

| strategy | 特点 |
|---|---|
| `filesystem`（默认） | 每 rank 独立写自己的 shard，简单可靠 |
| `filesystem_async` | 异步写盘，不阻塞训练循环（走 `AsyncCallsQueue`） |
| `fully_parallel` | 多 rank 并行写同一文件的不同 chunk |
| `torch` | 走 PyTorch 原生 `torch.distributed.checkpoint` |
| `cached_metadata_filesystem_reader` | 加载用，缓存 metadata 避免重复读 |
| `nvrx` | NVIDIA resilience 扩展，集成 `nvidia_resiliency_ext` |

## 十、training/checkpointing.py

[checkpointing.py](file:///workspace/megatron/training/checkpointing.py) 是 save/load 的训练循环层入口：

- `save_checkpoint(iteration, model, optimizer, opt_param_sched, ...)`：构造 state_dict，调 `dist_checkpointing.save`
- `load_checkpoint(model, optimizer, opt_param_sched, ...)`：调 `dist_checkpointing.load`，恢复模型/优化器/scheduler/iter
- `load_args_from_checkpoint`：从检查点 metadata 恢复 args
- 支持 MSC（Multi-Storage Client，见 [msc_utils.py](file:///workspace/megatron/core/msc_utils.py)）：检查点直接写 S3/GCS/Azure
- 与 rerun state machine 集成：rerun 模式下用专用检查点路径

### 10.1 异步保存队列

[async_utils.py](file:///workspace/megatron/training/async_utils.py) 的 `AsyncCallsQueue`：

```mermaid
sequenceDiagram
    autonumber
    participant Train as 训练循环
    participant Q as AsyncCallsQueue
    participant Worker as Persistent Async Worker
    participant FS as 文件系统

    Train->>Q: schedule_async_save  requests
    Q->>Worker: dispatch
    Worker->>FS: 异步写盘
    Train->>Train: 继续下一 step
    Train->>Q: maybe_finalize_async_save
    alt 写盘完成
        Q-->>Train: 完成  释放资源
    else 仍在写
        Q-->>Train: 等待
    end
    Note over Train,FS: 下一 save 间隔前必须 finalize 完上次
```

> 图 4：异步保存队列时序。`schedule_async_save` 把请求入队后立即返回，训练循环继续；persistent worker 异步写盘；下次 save 前调 `maybe_finalize_async_save` 确认上次完成。若失败回退到 nvrx 或 filesystem async saver。

## 十一、tools/checkpoint/ 多进程转换

[tools/checkpoint/](file:///workspace/tools/checkpoint) 提供 Megatron ↔ HuggingFace 等格式互转的 loader/saver 流水线：

| 文件 | 作用 |
|---|---|
| [convert.py](file:///workspace/tools/checkpoint/convert.py) | CLI 入口，启动 loader + saver 两个 `mp.Process` |
| [loader_base.py](file:///workspace/tools/checkpoint/loader_base.py) | `MegatronCheckpointLoaderBase` 基类 |
| [loader_core.py](file:///workspace/tools/checkpoint/loader_core.py) | mcore loader（`MegatronCheckpointLoaderLLM`） |
| [saver_base.py](file:///workspace/tools/checkpoint/saver_base.py) | `MegatronCheckpointSaverBase` 基类 |
| [saver_core.py](file:///workspace/tools/checkpoint/saver_core.py) | mcore saver（`MegatronCheckpointSaverLLM`） |
| [loader_llava.py](file:///workspace/tools/checkpoint/loader_llava.py) / [saver_llava.py](file:///workspace/tools/checkpoint/saver_llava.py) / [saver_hf_llava.py](file:///workspace/tools/checkpoint/saver_hf_llava.py) | LLaVA 变体 |
| [loader_mixtral_hf.py](file:///workspace/tools/checkpoint/loader_mixtral_hf.py) | Mixtral HF loader |
| [hybrid_conversion.py](file:///workspace/tools/checkpoint/hybrid_conversion.py) / [gpt_hybrid_conversion.py](file:///workspace/tools/checkpoint/gpt_hybrid_conversion.py) | Hybrid 转换 |
| [remap_gpt_dsa_to_mamba.py](file:///workspace/tools/checkpoint/remap_gpt_dsa_to_mamba.py) | GPT DSA → Mamba 重映射 |
| [dist_checkpoint_io.py](file:///workspace/tools/checkpoint/dist_checkpoint_io.py) | 分布式检查点 IO |
| [checkpoint_inspector.py](file:///workspace/tools/checkpoint/checkpoint_inspector.py) | 检查点查看器 |

### 11.1 消息协议

[convert.py](file:///workspace/tools/checkpoint/convert.py) 文档化了 loader→saver 的消息协议：

```mermaid
sequenceDiagram
    autonumber
    participant L as Loader Process
    participant Q as mp.Queue
    participant S as Saver Process

    L->>Q: Metadata Namespace  model_type  num_layers  ...
    S->>Q: 接收 metadata
    L->>Q: "embeddings"  dict of tensors
    S->>Q: 接收 embeddings
    loop 每个 transformer 层
        L->>Q: "transformer layer N"  dict of tensors
        S->>Q: 接收 layer N
    end
    L->>Q: "final layer norm"
    L->>Q: "pooler"  可选
    L->>Q: "lm head"  可选
    L->>Q: "exit"  完成或致命错误
    S->>S: 按目标并行度重分片  写盘
```

> 图 5：tools/checkpoint 多进程消息协议时序。Loader 与 Saver 是两个独立进程，通过 `mp.Queue` 通信。Loader 按约定顺序发送：先 metadata namespace（描述模型类型/层数/hidden_size 等），再按固定 key 发送各部分 tensor（"embeddings"、"transformer layer N"、"final layer norm"、"pooler"、"lm head"），最后发 "exit"。Saver 接收后按目标并行度（`--target-tensor-parallel-size` 等）重分片写盘。

### 11.2 saver_core 的 model_provider 调度

[saver_core.py](file:///workspace/tools/checkpoint/saver_core.py) 的 `import_model_provider` 根据 `md.model_type` 调度：

| model_type | 调用 |
|---|---|
| GPT | `model_provider` + `gpt_builder` |
| BERT | `pretrain_bert.model_provider` |
| ... | 其他 |

## 十二、MSC（Multi-Storage Client）

[msc_utils.py](file:///workspace/megatron/core/msc_utils.py) 提供 Multi-Storage Client 抽象，让检查点直接写到 S3/GCS/Azure 等对象存储，无需先落本地磁盘。详见 [docs/api-guide/core/dist_checkpointing.strategies.md](file:///workspace/docs/api-guide/core/dist_checkpointing.strategies.md) 与 [MSC_Integration.md](file:///workspace/megatron/core/MSC_Integration.md)。

## 十三、小结

数据侧：IndexedDataset 高效 mmap + helpers.cpp 加速 + BlendedDataset 多源混合 + HybridCPDataLoaderWrapper 适配 CP。分词器侧：model → library → parser 三层组合，文本/视觉两分支。检查点侧：ShardedTensor 抽象支持任意并行度互转，async 队列不阻塞训练，MSC 上云。tools/checkpoint 提供多进程 loader/saver 流水线做格式互转。下一篇 [07-Usage-Guide.md](file:///workspace/ReadCode/07-Usage-Guide.md) 给出实战使用指南。
