<div align="center">

# ⚖️ Swiss Legal Grounded Graph-RAG

**面向 265 万级多语言法律语料的两阶段混合检索与双向引文图谱引擎**

[![Kaggle Private LB](https://img.shields.io/badge/Private%20LB-0.13169-2ea44f?style=for-the-badge&logo=kaggle)](https://www.kaggle.com/competitions/llm-agentic-legal-information-retrieval)
[![Kaggle Public LB](https://img.shields.io/badge/Public%20LB-0.12348-007ec6?style=for-the-badge&logo=kaggle)](https://www.kaggle.com/competitions/llm-agentic-legal-information-retrieval)
[![Local Val CV](https://img.shields.io/badge/Local%20Val-0.1504-6f42c1?style=for-the-badge)](docs/experiments.md)
[![Corpus Scale](https://img.shields.io/badge/Corpus-2.65M%20Docs-orange?style=for-the-badge)](#系统架构)

[核心亮点](#核心亮点) · [系统架构](#系统架构) · [性能演进](#性能演进) · [精选教程](#精选教程) · [仓库结构](#仓库结构) · [快速开始](#快速开始)

</div>

---

## 🎯 项目简介

本项目是 Kaggle **[LLM Agentic Legal Information Retrieval](https://www.kaggle.com/competitions/llm-agentic-legal-information-retrieval)** 竞赛的端到端检索方案，解决**跨语言、超大规模、强引用依赖**的法律可溯源 RAG 问题：给定英文瑞士法律案情，从 **17.6 万条德语法条** 与 **247.6 万段多语言（德/法/意）联邦最高法院判例** 中精准召回所有应引用的法条与判例（Macro F1 评测）。

---

## ✨ 核心亮点

- **两阶段解耦架构（Laws → Court）**：避免 247 万长判例淹没 17.6 万短法条，先在干净法条库实现高精度定位，再以法条为锚点驱动判例检索。
- **双语混合 + 门控先验（Stage 1）**：对齐跨语言语义（BGE-M3 EN+DE + BM25-Char4 + 显式法条实体），剔除 **30.2% 噪声/废止条文**（零误伤），叠加 C7 门控法典分类器与自适应比例截断，单库 Public LB 达 **`0.12916`**。
- **双向引文图谱（Stage 2）**：硬剥离 15.5% 零命中叙事段，构建 **三级法条归因 + 非自引权威度 + M5 正向 2-hop BGE 共引 + M6 反向 BGE→BGer 共引**，使判例 `Recall@10` 提升 **4×**（`0.0529 → 0.2122`），核心图资产仅 ~45 MB。
- **分池归一化融合**：BGE 与 BGer 判例池各自独立归一化后再融合，消除量纲挤压，最终将 Private LB 推至 **`0.13169`**。

---

## 🏗️ 系统架构

```mermaid
flowchart LR
    Q["英文法律案情 Query"] --> T["德语/多语对齐 + 法律实体抽取"]

    subgraph S1["Stage 1 · 法条精检 (12.3 万干净法条)"]
        direction TB
        H["双语混合召回<br/>BGE-M3 EN+DE ∪ BM25-Char4 ∪ 显式法条"]
        R["Cross-Encoder 统一精排<br/>bge-reranker-v2-m3"]
        C7["C7 门控法典先验 + 自适应截断"]
        H --> R --> C7
    end

    subgraph S2["Stage 2 · 双向引文图谱 (209.2 万实质判例段)"]
        direction TB
        G1["三级法条归因 (Direct/Section/Decision)<br/>+ 非自引权威度 log1p(auth)"]
        G2["M5 正向 2-hop BGE 共引<br/>+ M6 反向 BGE→BGer 锚点共引"]
        F["BGE / BGer 分池归一化<br/>50% 文本向量 + 50% 图特征"]
        G1 --> G2 --> F
    end

    T --> S1
    C7 -->|"Top-20 干净法条种子"| S2
    C7 --> OUT["最终精准引用集合<br/>Private LB 0.13169"]
    F --> OUT
```

---

## 📈 性能演进

| 阶段 | 核心方案 | 检索语料 | Local `val` | Public LB | **Private LB** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **V0** | 纯英文 BM25 基线（跨语言 IDF 劫持） | 法条 | `0.0000` | `0.00000` | — |
| **V0.5** | 德语翻译 + BM25 Word+Char4 | 法条 | `0.0309` | `0.02866` | `0.05178` |
| **V0.6** | + 法典实体索引 & 显式法条正则（**零神经模型**） | 法条 | `0.0955` | `0.09223` | `0.09069` |
| **V1.5 → V2** | BGE-M3 双语 Hybrid + `bge-reranker-v2-m3` 精排 | 法条 | `0.0955` | `0.06177` | `0.08260` |
| **V3** | 词法/实体 ∪ 双语向量 → 统一精排 + 自适应截断 | 法条 | `0.1295` | `0.12108` | `0.10736` |
| **V3 + C7 + Clean** | + 剔除 30.2% 噪声法条 + 门控法典分类器 | 法条 | `0.1416` | **`0.12916`** | `0.11488` |
| **V4** | 接入判例库（纯文本/向量硬搜，无图） | 法条 + 判例 | `0.1412` | `0.11467` | `0.10949` |
| **V5 + Graph** | + 叙事段剥离 + M5/M6 双向引文图谱 | 法条 + 判例 | `0.1473` | `0.11200` | `0.12068` |
| **V3.5 + Graph** | **干净法条库扩池重排 + C7 种子 + 双向引文图谱** | **法条 + 判例** | **`0.1504`** | **`0.12348`** | **`0.13169`** |

> 完整消融实验、参数细节与负发现详见 [`docs/experiments.md`](docs/experiments.md)。

---

## 📘 精选教程

提供完整的端到端复现与原理讲解 Notebook（可直接导入 Kaggle 运行）：

- 🇨🇳 **中文完整实战指南**：[`notebooks/Legal_IR_TwoStage_Graph_RAG_0.13169.ipynb`](notebooks/Legal_IR_TwoStage_Graph_RAG_0.13169.ipynb)
- 🇬🇧 **English Walkthrough**：[`notebooks/Legal_IR_TwoStage_Graph_RAG_0.13169_EN.ipynb`](notebooks/Legal_IR_TwoStage_Graph_RAG_0.13169_EN.ipynb)

---

## 📂 仓库结构

```text
├── notebooks/                  # 端到端展示与 Kaggle 复现 Notebook（中/英 + legacy）
├── src/
│   ├── stage1_laws/            # 阶段 1：法条检索（BM25、实体索引、法典先验、噪音过滤）
│   ├── stage2_graph/           # 阶段 2：判例异构图构建（三级归因、权威度、M5/M6 共引）
│   ├── fusion/                 # 多路候选融合、分池归一化与自适应截断
│   ├── colab/                  # Colab GPU 向量编码与 Cross-Encoder 精排脚本
│   └── eval/                   # Macro F1 评测指标与本地消融脚本
├── assets/                     # 轻量级预处理文件（翻译 Query、抽取法律实体）
├── submissions/                # 各阶段里程碑 Kaggle 提交文件（最优：submission_v35_graph_k5.csv）
└── docs/                       # 完整实验日志与消融记录
```

---

## 🚀 快速开始

1. 将 Kaggle 竞赛数据放入本地 `data/` 目录（`laws_de.csv`、`court_considerations.csv`、`train.csv`、`val.csv`、`test.csv`）。
2. 运行脚本时将 `src/` 子模块加入 `PYTHONPATH`：

```bash
export PYTHONPATH="src/eval:src/stage1_laws:src/stage2_graph:src/fusion:src/colab"

# 示例：运行零神经模型 BM25 + 法律实体基线（Public 0.09223）
python3 src/stage1_laws/baseline_bm25_de_entity_laws.py
```

3. 完整两阶段 Graph-RAG 端到端流程（含 Stage 1 精排与 Stage 2 图谱融合）推荐直接打开 [`notebooks/Legal_IR_TwoStage_Graph_RAG_0.13169.ipynb`](notebooks/Legal_IR_TwoStage_Graph_RAG_0.13169.ipynb) 查看与运行。
