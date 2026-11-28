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
