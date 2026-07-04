# Megatron-LM 代码深度分析文档

本目录包含对 `/workspace` 下 NVIDIA Megatron-LM 仓库的深度代码分析文档，共 8 篇 + 本索引。文档采用「总 → 分 → 总」结构，每篇配 mermaid 图与说明。

## 文档清单

| 编号 | 文档 | 内容 | 类型 |
|---|---|---|---|
| 00 | [00-Overview.md](file:///workspace/ReadCode/00-Overview.md) | 项目总览与设计理念 | 总 |
| 01 | [01-Architecture.md](file:///workspace/ReadCode/01-Architecture.md) | 整体架构与代码组织 | 分 |
| 02 | [02-Parallelism-Core.md](file:///workspace/ReadCode/02-Parallelism-Core.md) | 并行计算核心（TP/PP/CP/DP/SP/EP） | 分 |
| 03 | [03-Transformer-Core.md](file:///workspace/ReadCode/03-Transformer-Core.md) | Transformer 模型核心 | 分 |
| 04 | [04-Training-Loop.md](file:///workspace/ReadCode/04-Training-Loop.md) | 训练循环与初始化 | 分 |
| 05 | [05-Optimizer-Distributed.md](file:///workspace/ReadCode/05-Optimizer-Distributed.md) | 优化器与分布式参数 | 分 |
| 06 | [06-Data-Checkpoint.md](file:///workspace/ReadCode/06-Data-Checkpoint.md) | 数据流水线、分词器与检查点 | 分 |
| 07 | [07-Usage-Guide.md](file:///workspace/ReadCode/07-Usage-Guide.md) | 使用指南 | 总 |
| 08 | [08-Cases-Summary.md](file:///workspace/ReadCode/08-Cases-Summary.md) | 案例分析与设计哲学总结 | 总 |

## 按角色推荐阅读顺序

```mermaid
graph LR
    subgraph U["使用者"]
        U1["00 总览"]
        U2["07 使用指南"]
        U3["08 案例"]
    end
    subgraph D["二次开发者"]
        D1["01 架构"]
        D2["02 并行"]
        D3["03 Transformer"]
        D4["04 训练循环"]
        D5["05 优化器"]
        D6["06 数据检查点"]
    end
    subgraph C["贡献者"]
        C1["AGENTS.md"]
        C2["00 总览"]
        C3["08 设计哲学"]
        C4["skills  各 SKILL.md"]
    end

    U1 --> U2 --> U3
    D1 --> D2 --> D3 --> D4 --> D5 --> D6
    C1 --> C2 --> C3 --> C4

    style U fill:#e3f2fd
    style D fill:#fff4e1
    style C fill:#fce4ec
```

> 图：按角色推荐阅读顺序。使用者从总览到指南到案例；二次开发者从架构逐层深入；贡献者先读 AGENTS.md 规范，再读总览与设计哲学，最后查 skills 各 SKILL.md。

## 源码导航表

文档中所有 `file:///` 链接均指向 `/workspace` 下的真实源码。常用入口：

| 类别 | 文件 |
|---|---|
| 入口脚本 | [pretrain_gpt.py](file:///workspace/pretrain_gpt.py), [pretrain_hybrid.py](file:///workspace/pretrain_hybrid.py), [pretrain_vlm.py](file:///workspace/pretrain_vlm.py) |
| Builder | [gpt_builders.py](file:///workspace/gpt_builders.py), [hybrid_builders.py](file:///workspace/hybrid_builders.py), [model_provider.py](file:///workspace/model_provider.py) |
| 训练循环 | [megatron/training/training.py](file:///workspace/megatron/training/training.py), [initialize.py](file:///workspace/megatron/training/initialize.py) |
| 并行 | [megatron/core/parallel_state.py](file:///workspace/megatron/core/parallel_state.py), [process_groups_config.py](file:///workspace/megatron/core/process_groups_config.py) |
| Transformer | [megatron/core/transformer/](file:///workspace/megatron/core/transformer) |
| 优化器 | [megatron/core/optimizer/](file:///workspace/megatron/core/optimizer) |
| 分布式 | [megatron/core/distributed/](file:///workspace/megatron/core/distributed) |
| 数据 | [megatron/core/datasets/](file:///workspace/megatron/core/datasets) |
| 检查点 | [megatron/core/dist_checkpointing/](file:///workspace/megatron/core/dist_checkpointing), [tools/checkpoint/](file:///workspace/tools/checkpoint) |
| 示例 | [examples/](file:///workspace/examples) |
| 文档 | [docs/](file:///workspace/docs) |
| Skills | [skills/](file:///workspace/skills) |
| 规范 | [AGENTS.md](file:///workspace/AGENTS.md) |

## 文档规范

- **语言**：中文（代码标识符、文件名、API 名保留英文原词）
- **结构**：每篇含「概述 / 详解 / 小结」三段
- **配图**：每篇 ≥1 张 mermaid 图，附 `> 图 X：...说明...`
- **代码引用**：`[文件名](file:///workspace/绝对路径#L起始-L结束)`，可点击跳转
- **术语**：首次出现中英对照

## 版本信息

- 撰写日期：2026-07-05
- 仓库版本：0.15.0（dev 分支含 DeepSeek-V4 初始支持）
- 文档基于 `/workspace` 当前 HEAD 撰写，后续版本变更请参考 [docs/get-started/releasenotes.md](file:///workspace/docs/get-started/releasenotes.md)
