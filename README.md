# LLM Agentic Legal Information Retrieval

Kaggle 比赛 [LLM Agentic Legal Information Retrieval](https://www.kaggle.com/competitions/llm-agentic-legal-information-retrieval) 的实验与方案仓库。

---

## V0 Baseline：纯 BM25 + 传统分词（`laws_de.csv`）

不依赖 BGE 等神经向量模型，纯 Python + NumPy 倒排索引实现 Okapi BM25（$k_1=1.5, b=0.75$），作为后续语义检索与 Agentic RAG 方案的对标下界。

### 实验结果（语料库：`laws_de.csv`，175,933 条德语法条）

| 分词方法 | `val.csv` (英→德) Macro F1 | `val.csv` R@100 | `train.csv` (德→德) Macro F1 (K=5) | `train.csv` LawOnly F1 | `train.csv` Overall R@100 | `train.csv` LawOnly R@100 | Kaggle Public LB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25-Word (基础正则分词)** | `0.0000` | `0.0000` | `0.0212` | `0.0237` | `0.0915` | `0.2412` | `0.00000` |
| **BM25-Word+Norm+Stem (去变音+去停用词+轻词干)** | `0.0000` | `0.0000` | `0.0273` | `0.0303` | `0.1311` | `0.2940` | — |
| **BM25-Word+Char4 (词 + 字符 4-gram)** | `0.0000` | `0.0000` | **`0.0319`** | **`0.0351`** | **`0.1787`** | **`0.3449`** | — |

---

## V0.5：纯翻译德语 Query + BM25（`laws_de.csv`）

将 `val.csv`（10 条）与 `test.csv`（40 条）英文 Query 纯翻译为瑞士法律德语并保存至 [`queries_de.csv`](queries_de.csv)，复用相同的 `FastBM25` 倒排索引与三种分词策略（[`baseline_bm25_de_laws.py`](baseline_bm25_de_laws.py)）。

### 实验结果（语料库：`laws_de.csv`）

| 分词方法 | `val_de` Macro F1 (K=5) | `val_de` LawOnly F1 | `val_de` Overall R@100 | `val_de` LawOnly R@100 | Kaggle Public LB | Kaggle Private LB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25-Word (基础正则)** | `0.0133` | `0.0143` | `0.0187` | `0.0228` | — | — |
| **BM25-Word+Norm+Stem** | `0.0267` | `0.0286` | `0.0676` | `0.0816` | — | — |
| **BM25-Word+Char4** | **`0.0309`** | **`0.0369`** | **`0.0815`** | **`0.1165`** | **`0.02866`** | **`0.05178`** |

- 纯翻译成德语后，跨语言 `0.0000` 问题完全消除，`val_de` Macro F1（`0.0309`）几乎追平原生德语 `train.csv`（`0.0319`），且与 Kaggle Public LB（`0.02866`）高度一致。
- 零神经模型、仅取 `K=5`，在 `laws_de.csv` 单库上已达到 V1 BGE-M3 Hybrid（Public `0.03213` / Private `0.06068`）约 85%–89% 的水平。

---

## V1 Baseline：BGE-M3 Dense + Sparse + Hybrid（`laws_de.csv`）

在 Colab **NVIDIA L4 (23GB)** 上使用纯 `PyTorch + transformers` 离线兼容实现 [`baseline_bge_m3_laws.py`](baseline_bge_m3_laws.py)（及 [`colab_v1_bge_m3_laws.ipynb`](colab_v1_bge_m3_laws.ipynb)、[`run_on_colab.py`](run_on_colab.py)），对 `laws_de.csv` 全部 175,933 条德语法条（拼接 `citation | title + text`，`max_length=256`, `bf16`）一次编码生成 **Dense（1024 维）+ Sparse（BGE-M3 词权重转 SciPy CSR 矩阵）**，直接用原始英文 `val.csv` / `test.csv` 进行跨语言检索。

### 实验结果（语料库：`laws_de.csv`，英文 Query → 德语法条）

| 策略 | 最优 K | `val.csv` Overall Macro F1 | `val.csv` R@20 / R@100 | `val.csv` LawOnly F1 | `val.csv` LawOnly R@100 | Kaggle Public LB | Kaggle Private LB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sparse Only** (BGE-M3 词权重) | 5 | `0.0087` | `0.0056 / 0.0111` | `0.0125` | `0.0182` | — | — |
| **Dense Only** (BGE-M3 向量) | 25 | `0.0286` | `0.0181 / 0.0620` | `0.0344` | `0.0896` | — | — |
| **Hybrid RRF (0.6D + 0.4S)** | 25 | `0.0286` | `0.0181 / 0.0648` | `0.0344` | `0.0937` | — | — |
| **Hybrid Linear (0.65D + 0.35S)** | **20** | **`0.0438`** | **`0.0417 / 0.0650`** | **`0.0564`** | **`0.1054`** | **`0.03213`** | **`0.06068`** |

- **Dense + Sparse 线性融合收益显著**：英文查德文时纯 Sparse 仅 `0.0087`，但与 Dense 线性融合后 `val.csv` Macro F1 从 `0.0286` 提升至 `0.0438`（+53%），Sparse 有效补全了题干中出现的专有名词与法条缩写。
- **主要瓶颈**：将 ~1,500 字长案情直接压缩为单个 1024 维向量会稀释多维度法律争议点（LawOnly R@100 仅 `10.5%`），且 175,933 条法条中大量冷门行政条例会稀释核心法典排名；下一步方向为 **德语翻译 + Query 拆解 + Cross-Encoder Reranker（`bge-reranker-v2-m3`）+ 接入 `court_considerations.csv`**。

## 核心总结

1. **跨语言鸿沟 + 稀有英文词 IDF 劫持（导致 `val.csv` 英→德直接 `0.0000`）**：英文 Query 和德文 Document 本身几乎没有重合词，少数含英文引用的无关法条反而拿到极高 IDF，把所有结果全“带偏”了。
2. **德语复合词粘连问题（导致纯空格分词在德→德上召回偏低）**：空格切词无法拆开德语长复合词，换成 Char 4-gram 后法条 `R@100` 从 `24.1%` 提升到了 `34.5%`。
3. **案情描述与法条之间的“语义鸿沟”**：Query 讲的是具体生活/案件事实（比如“夜间抢走 5600 欧元快递包、证人已问完”），而法条写的是高度抽象的法律要件（比如“有串供之虞”“比例原则”），即便同是德语，字面用词也大不相同——这部分必须靠 **语义向量模型（如 BGE-M3）** 或 **LLM 查询改写/法律概念提取** 才能补齐。（另外，目前实验只查了法条库 `laws_de.csv`，还没查占 30%~40% 金标的判例库 `court_considerations.csv`。）

## 快速运行

将比赛数据放入 `data/` 目录后运行：

```bash
python3 baseline_bm25_laws.py
```

脚本会依次评测三种传统分词方式在 `val.csv`（英→德）和 `train.csv`（德→德）上的表现，并生成 `submission_bm25_laws.csv`。
