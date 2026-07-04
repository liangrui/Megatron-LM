# 03 - Transformer 模型核心

> 本篇深入 `megatron/core/transformer/` 与 `megatron/core/models/` 的实现，覆盖层/块抽象、注意力（含 MLA/MTP）、MLP、MoE、spec 装配、CUDA Graph、激活重计算。阅读前置：[02-Parallelism-Core.md](file:///workspace/ReadCode/02-Parallelism-Core.md)。

## 一、概述

`transformer/` 子包是模型实现的「积木箱」：它不直接定义 GPT/BERT 等完整模型，而是提供可组合的层（Layer）、块（Block）、注意力（Attention）、MLP、MoE 等构建块，以及把构建块组装成完整模型的 `ModuleSpec` 机制。`models/` 子包则用这些积木拼出 GPT、Hybrid、BERT、T5、VLM 等具体模型。

设计上遵循三个原则：

1. **spec 驱动**：模型结构由 `ModuleSpec` 描述，可被 `--spec` 参数替换
2. **并行感知**：每个构建块内部直接使用 `ColumnParallelLinear`/`RowParallelLinear` 等 TP 算子
3. **可组合**：Attention、MLP、MoE 是独立的 `MegatronModule`，通过 spec 拼装

## 二、MegatronModule 基类

[transformer/module.py](file:///workspace/megatron/core/transformer/module.py) 定义 `MegatronModule(torch.nn.Module)`，是所有 mcore 模型构建块的基类。它扩展了：

- `config`：持有 `TransformerConfig`，所有构建块共享同一份配置
- `inference_context`：推理时的 KV cache 上下文
- `inter_attention_layer_number` / `layer_number`：用于 PP 中的层定位
- `enable_cuda_graph`：标记是否参与整迭代 CUDA Graph 捕获

## 三、配置数据类

[transformer/transformer_config.py](file:///workspace/megatron/core/transformer/transformer_config.py) 定义：

- **`TransformerConfig(ModelParallelConfig)`**：在并行配置基础上加 `num_layers`、`hidden_size`、`num_attention_heads`、`num_query_groups`（GQA）、`ffn_hidden_size`、`activation_func`、`kv_channels`、`max_position_embeddings` 等
- **`MLATransformerConfig(TransformerConfig)`**：扩展 DeepSeek V3 风格 MLA 参数 `q_lora_rank`、`kv_lora_rank`、`qk_head_dim`、`qk_pos_emb_head_dim`、`v_head_dim`、`qk_rope_after_norm`

详见 [01-Architecture.md 图 4](file:///workspace/ReadCode/01-Architecture.md)。

## 四、TransformerLayer 与 TransformerBlock

### 4.1 层与块的关系

- **`TransformerLayer`**（[transformer_layer.py](file:///workspace/megatron/core/transformer/transformer_layer.py)）：单个 Transformer 层 = input LayerNorm → Self Attention → residual → post LayerNorm → MLP → residual（可选 Cross Attention）
- **`TransformerBlock`**（[transformer_block.py](file:///workspace/megatron/core/transformer/transformer_block.py)）：多个 `TransformerLayer` 的容器，参与 PP 切分、激活重计算、CUDA Graph 捕获

### 4.2 层内数据流

```mermaid
graph TB
    In["输入 hidden_states"]
    LN1["input_layernorm  RMSNorm 或 LayerNorm"]
    SA["SelfAttention"]
    Res1["+ residual"]
    LN2["pre_mlp_layernorm"]
    Branch{"有 MoE?"}
    MLP["MLP  Gated MLP"]
    MoE["MoELayer  路由 + 专家"]
    Res2["+ residual"]
    Out["输出 hidden_states"]

    In --> LN1
    LN1 --> SA
    SA --> Res1
    Res1 --> LN2
    LN2 --> Branch
    Branch -->|否| MLP
    Branch -->|是| MoE
    MLP --> Res2
    MoE --> Res2
    Res2 --> Out

    style SA fill:#fff4e1
    style MLP fill:#e3f2fd
    style MoE fill:#fce4ec
```

> 图 1：TransformerLayer 内部数据流。前置 LayerNorm → Self Attention → residual；后置 LayerNorm → MLP 或 MoE（二选一，由 `num_experts` 决定）→ residual。SP 模式下 LayerNorm 在序列维切分，进 Attention 前再 gather。

## 五、注意力家族

[transformer/attention.py](file:///workspace/megatron/core/transformer/attention.py) 定义注意力抽象基类与具体实现：

| 类 | 用途 |
|---|---|
| `Attention` | 抽象基类，定义 builder protocol 与 forward 接口 |
| `SelfAttention` | 自注意力（标准 transformer） |
| `CrossAttention` | 交叉注意力（T5 decoder） |

### 5.1 DotProductAttention

[transformer/dot_product_attention.py](file:///workspace/megatron/core/transformer/dot_product_attention.py) 的 `DotProductAttention` 是核心算子：Q·K^T/√d → softmax → ·V。支持：

- Flash Attention（通过 TE 或 FlashAttn backend）
- CP 切分（长序列跨 GPU）
- THD 打包（变长序列）
- FP8/FP4 量化

### 5.2 Multi-Latent Attention（MLA）

[transformer/multi_latent_attention.py](file:///workspace/megatron/core/transformer/multi_latent_attention.py) 实现 DeepSeek V3 风格 MLA：把 Q/K/V 压缩到低秩潜空间再计算，大幅减少 KV cache 显存。

```mermaid
graph LR
    subgraph STD["标准 Attention"]
        H1["hidden"]
        WQ["W_q  hidden → num_heads × head_dim"]
        WK["W_k  hidden → num_kv_heads × head_dim"]
        WV["W_v  hidden → num_kv_heads × head_dim"]
        Q1["Q"]
        K1["K"]
        V1["V"]
        Attn1["scaled dot product"]
        H1 --> WQ --> Q1
        H1 --> WK --> K1
        H1 --> WV --> V1
        Q1 --> Attn1
        K1 --> Attn1
        V1 --> Attn1
    end
    subgraph MLA["MLA  DeepSeek V3"]
        H2["hidden"]
        DQ["down_proj  q_lora_rank"]
        UQ["up_proj  qk_head_dim + qk_pos_emb_head_dim"]
        DKV["down_proj  kv_lora_rank  共享"]
        UKV["up_proj  qk_head_dim + v_head_dim"]
        Latent["kv_latent  低秩"]
        Q2["Q"]
        K2["K"]
        V2["V"]
        Attn2["scaled dot product"]
        H2 --> DQ --> UQ --> Q2
        H2 --> DKV --> Latent
        Latent --> UKV --> K2
        Latent --> UKV --> V2
        Q2 --> Attn2
        K2 --> Attn2
        V2 --> Attn2
    end

    style STD fill:#e3f2fd
    style MLA fill:#fce4ec
```

> 图 2：标准 Attention vs MLA 对比。标准 Attention 用三个独立投影 W_q/W_k/W_v 直接产出 Q/K/V；MLA 先把 hidden 压到低秩 latent（kv_lora_rank），再 up_proj 出 K/V，KV cache 只需存 latent，显存大幅省。Q 也走单独的 down/up 投影（q_lora_rank）。

### 5.3 Multi-Token Prediction（MTP）

[transformer/multi_token_prediction.py](file:///workspace/megatron/core/transformer/multi_token_prediction.py) 实现 MTP 块：一次预测多个未来 token（如 DeepSeek V3 的 1+MTP）。`get_mtp_ranks` 决定哪些 rank 跑 MTP，`mtp_on_this_rank` 判断当前 rank 是否执行。参考 [docs/images/multi_token_prediction/MTP_implementation.png](file:///workspace/docs/images/multi_token_prediction/MTP_implementation.png)。

### 5.4 实验性 attention 变体

[transformer/experimental_attention_variant/](file:///workspace/megatron/core/transformer/experimental_attention_variant) 含 DSA（Delta Sparse Attention）、absorbed MLA 等实验性变体，通过 `--experimental-attention-variant` 选择。

## 六、MLP

[transformer/mlp.py](file:///workspace/megatron/core/transformer/mlp.py) 实现：

- **`MLP`**：标准 MLP = ColumnParallelLinear → activation → RowParallelLinear
- **`GatedMLP`**：门控 MLP（SwiGLU 等）= 两个 ColumnParallelLinear（gate + up）→ 元素级门控 → RowParallelLinear。`activation_func` 决定门控函数（swiglu/geglu/relu-squared 等，见 [activations.py](file:///workspace/megatron/core/activations.py)）

Gated MLP 的 `ffn_hidden_size` 通常是 `hidden_size` 的 2× 或 3× 倍数，取决于实现。

## 七、MoE（混合专家）

[transformer/moe/](file:///workspace/megatron/core/transformer/moe) 是 MoE 实现：

| 文件 | 作用 |
|---|---|
| [moe_layer.py](file:///workspace/megatron/core/transformer/moe/moe_layer.py) | `MoELayer` 主类，编排 router → dispatcher → experts |
| [router.py](file:///workspace/megatron/core/transformer/moe/router.py) | Top-k 路由（含负载均衡 loss） |
| [token_dispatcher.py](file:///workspace/megatron/core/transformer/moe/token_dispatcher.py) | 跨 EP 组分发 token（all-to-all） |
| [experts.py](file:///workspace/megatron/core/transformer/moe/experts.py) | 专家 MLP 集合 |
| [fused_a2a.py](file:///workspace/megatron/core/transformer/moe/fused_a2a.py) | 融合 all-to-all 通信 |
| [shared_experts.py](file:///workspace/megatron/core/transformer/moe/shared_experts.py) | 共享专家（DeepSeek V3 风格，所有 token 都过） |
| [paged_stash.py](file:///workspace/megatron/core/transformer/moe/paged_stash.py) | 分页缓存（激活卸载） |
| [upcycling_utils.py](file:///workspace/megatron/core/transformer/moe/upcycling_utils.py) | 从 dense 模型 upcycle 到 MoE |
| [router_replay.py](file:///workspace/megatron/core/transformer/moe/router_replay.py) | 路由重放（用于调试/对齐） |

### MoE token 路由流程

```mermaid
sequenceDiagram
    autonumber
    participant L as MoELayer
    participant R as Router
    participant D as TokenDispatcher
    participant E as Experts
    participant A2A as All-to-All

    L->>R: hidden_states
    R->>R: 计算 routing_logits
    R->>R: top-k 选专家  含负载均衡
    R-->>L: routing_weights, indices
    L->>D: hidden_states + routing
    D->>A2A: all-to-all dispatch  token 跨 EP 组
    A2A->>E: 各专家收到自己负责的 token
    E->>E: 专家 MLP forward
    E->>A2A: all-to-all combine  返回原 rank
    A2A->>D: 聚合结果
    D-->>L: weighted combine  按 routing_weights 加权
    L-->>L: 输出
```

> 图 3：MoE token 路由流程。Router 计算 routing logits 并选 top-k 专家；TokenDispatcher 通过两次 all-to-all（dispatch + combine）跨 EP 组路由 token；专家计算后按 routing weights 加权聚合。`shared_experts` 若启用则与 MoE 并行（所有 token 都过共享专家）。`fused_a2a` 把 dispatch 与上一层的 combine 融合，减少通信次数。

## 八、Spec 装配机制

[transformer/spec_utils.py](file:///workspace/megatron/core/transformer/spec_utils.py) 是 spec 机制的核心：

```python
def import_module(path):
    """从 'package.module' 字符串动态导入并返回模块对象"""
    module, func_name = path.rsplit(".", 1)
    mod = importlib.import_module(module)
    return getattr(mod, func_name)
```

`ModuleSpec` 描述「某层应该用哪个类、哪些子模块」。例如 `get_gpt_layer_with_transformer_engine_spec(config, ...)` 返回一个 `ModuleSpec`，其中 `submodules.self_attention = ModuleSpec(SelfAttention, params={"qkv_size": ...})`。

### Spec 到模型的装配

```mermaid
graph LR
    Args["args.spec  或默认选择"]
    Loader["import_module  spec_utils.py"]
    Spec["ModuleSpec  含 layer_specs 列表"]
    BlockSpec["TransformerBlockSpec"]
    Builder["gpt_builder / hybrid_builder"]
    Model["GPTModel / HybridModel"]

    Args -->|优先| Loader
    Loader --> Spec
    Spec --> BlockSpec
    BlockSpec --> Builder
    Builder --> Model

    style Spec fill:#fff4e1
    style Model fill:#e3f2fd
```

> 图 4：spec 到模型的装配流程。`--spec` 参数（或默认选择）→ `import_module` 动态加载 → 得到 `ModuleSpec` 列表 → 包装为 `TransformerBlockSpec` → builder 实例化 `GPTModel`。用户可在不改源码前提下自定义 spec 模块路径。

## 九、CUDA Graph 捕获

### 9.1 局部 CUDA Graph

[transformer/cuda_graphs.py](file:///workspace/megatron/core/transformer/cuda_graphs.py) + [cuda_graph_config.py](file:///workspace/megatron/core/transformer/cuda_graph_config.py) 提供层级别的 CUDA Graph 捕获配置。

### 9.2 整迭代 CUDA Graph

[full_cuda_graph.py](file:///workspace/megatron/core/full_cuda_graph.py) 的 `FullCudaGraphWrapper` 捕获整个训练迭代（前向+反向+优化器），消除 kernel launch 开销。提供进程级单例 `_shared_graph_pool` 与 `_shared_capture_stream`。在 `training.py` 中按需启用。

## 十、激活重计算

[core/recompute.py](file:///workspace/megatron/core/recompute.py) 的 `checkpointed_forward(...)` 实现激活检查点：

- 前向不保存中间激活，反向时重计算
- 支持 `custom(start, end)` 自定义重计算范围
- 支持 FP8/FP4 上下文穿越重计算
- 集成 TE 的 `te_checkpoint`（TE 提供更高效的融合实现）

## 十一、模型家族

`megatron/core/models/` 用上述积木拼出完整模型：

| 子包 | 模型 | 关键类 |
|---|---|---|
| [gpt/](file:///workspace/megatron/core/models/gpt) | GPT decoder | `GPTModel`, `GPTLayerSpecs` |
| [hybrid/](file:///workspace/megatron/core/models/hybrid) | Hybrid（Mamba+Attention） | `HybridModel` |
| [bert/](file:///workspace/megatron/core/models/bert) | BERT encoder | `BERTModel` |
| [T5/](file:///workspace/megatron/core/models/T5) | T5 encoder-decoder | `T5Model` |
| [mamba/](file:///workspace/megatron/core/models/mamba) | 纯 Mamba（已并入 hybrid） | 兼容 shim |
| [multimodal/](file:///workspace/megatron/core/models/multimodal) | LLaVA 风格 VLM | `LLaVAModel` |
| [vision/](file:///workspace/megatron/core/models/vision) | CLIP-ViT, RADIO | `CLIPViT`, `RADIO` |
| [huggingface/](file:///workspace/megatron/core/models/huggingface) | HF 适配器 | CLIP/FastConformer/Qwen |
| [mimo/](file:///workspace/megatron/core/models/mimo) | Multimodal-in-multimodal-out | `MIMOModel` |
| [common/](file:///workspace/megatron/core/models/common) | 共享模块 | embeddings, language/vision modules |

### 11.1 GPTModel 结构

`GPTModel` 由 `embedding` → `decoder`（含 `TransformerBlock`）→ `output_layer`（lm_head，可选 ColumnParallel）组成。`pre_process=True` 的 stage 持有 embedding，`post_process=True` 的 stage 持有 output_layer，中间 stage 只有 decoder。VP 模式下每 GPU 持有多个不连续 chunk。

### 11.2 HybridModel 结构

`HybridModel` 用 `hybrid_stack_spec` 描述每层是 attention 层还是 Mamba 层（来自 `ssm/mamba_hybrid_layer_allocation.py`），让用户自由混搭。这是 Mamba 被并入 Hybrid 路径的原因——纯 Mamba 只是 Hybrid 的特例。

## 十二、Attention/MLP/MoE 选择决策树

```mermaid
graph TD
    Start["构建 layer"]
    IsSpec{"args.spec 指定?"}
    UseSpec["用 spec 中的层实现"]
    IsExp{"experimentalAttentionVariant?"}
    UseExp["实验性 attention 变体层"]
    IsMoE{"args.num_experts > 0?"}
    UseMoE["MoE block spec"]
    IsHetero{"heterogeneous config?"}
    UseHetero["异构层 spec  每层可不同"]
    IsTE{"transformer_impl == transformer_engine?"}
    UseTE["TE 层 spec"]
    UseLocal["local 层 spec"]
    IsInf{"inference_optimized?"}
    UseInf["推理优化 spec"]

    Start --> IsSpec
    IsSpec -->|是| UseSpec
    IsSpec -->|否| IsInf
    IsInf -->|是| UseInf
    IsInf -->|否| IsExp
    IsExp -->|是| UseExp
    IsExp -->|否| IsMoE
    IsMoE -->|是| UseMoE
    IsMoE -->|否| IsHetero
    IsHetero -->|是| UseHetero
    IsHetero -->|否| IsTE
    IsTE -->|是| UseTE
    IsTE -->|否| UseLocal

    style Start fill:#e1f5ff
    style UseInf fill:#fce4ec
    style UseTE fill:#fff4e1
```

> 图 5：Attention/MLP/MoE 选择决策树。优先级：用户 spec → 推理优化 → 实验性 attention → MoE → 异构层 → TE/local。MTP block spec 在选定后单独构建（若 `--mtp-num-layers`）。

## 十三、小结

`transformer/` 通过 `MegatronModule` 基类 + `TransformerConfig` + `ModuleSpec` 三件套实现可组合的模型积木。Attention 家族覆盖标准/MLA/MTP/实验性变体；MLP 与 MoE 二选一；所有积木内部直接使用 TP 算子感知并行。`models/` 用积木拼出 GPT/Hybrid/BERT/T5/VLM 等完整模型。Mamba 已被并入 Hybrid 路径。下一篇 [04-Training-Loop.md](file:///workspace/ReadCode/04-Training-Loop.md) 将深入训练循环如何调度这些模型。
