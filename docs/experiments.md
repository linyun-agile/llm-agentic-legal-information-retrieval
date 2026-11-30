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

## V0.6：德语 BM25-Word+Char4 + 专有法律实体索引（`laws_de.csv`）

在 V0.5 基础上，针对瑞士法律语料中的结构化专有实体建立独立索引并进行消融实验（[`baseline_bm25_de_entity_laws.py`](baseline_bm25_de_entity_laws.py)，抽取结果见 [`legal_entities_extracted.json`](legal_entities_extracted.json)）：
- **`LawCodeEntityIndex`**：覆盖 `laws_de.csv` 中 1,064 个法典代码（`ZGB`、`OR`、`StPO`、`StGB`、`ZPO`、`SchKG`、`IPRG`、`IVG`、`UVG` 等）及德语法典全称/领域词映射，压制无关部门条例干扰。
- **`CitationEntityIndex`**：精确解析 Query 中显式提及的法条引用（如 `Art. 221 Abs. 1 lit. b StPO`、`Art. 41 OR`、`Art. 839 ZGB`），并映射至对应条款与段落。

### 消融实验结果（语料库：`laws_de.csv`）

| 实验配置 | `val_de` 最佳 K | `val_de` Macro F1 | `val_de` LawOnly F1 | `val_de` LawOnly R@100 | `train` F1@5 (N=1,139) | Kaggle Public LB | Kaggle Private LB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. Base BM25-Word+Char4 (V0.5)** | 3 | `0.0352` | `0.0424` | `0.1165` | `0.0319` | `0.02866` (K=5) | `0.05178` (K=5) |
| **D2. Base + LegalTerm + LawCode** | 15 | `0.0389` | `0.0510` | `0.1411` | `0.0370` | — | — |
| **D1. Base + LawCode（去 LegalTerm）** | 3 | `0.0443` | `0.0535` | `0.1437` | `0.0385` | — | — |
| **E2. Base + LegalTerm + LawCode + Citation** | 10 | `0.0803` | `0.1056` | `0.1779` | `0.0578` | — | — |
| **E1. Base + LawCode + Citation（去 LegalTerm）** | **3** | **`0.0955`** | **`0.1327`** | **`0.1946`** | **`0.0602`** | **`0.09223`** | **`0.09069`** |

- **负发现**：单独的 `LegalTerm-BM25`（仅大写名词、无 Char 4-gram）会轻微稀释复合词匹配能力；去掉后 `E1` 在 `val_de`（`0.0955`）与 `train`（`0.0602`）上全面更优。
- **线上突破**：零神经模型、仅取 `K=3`，Public LB 从 `0.02866` 跃升至 **`0.09223`**（Private **`0.09069`**），超越同期 `BGE-M3 + bge-reranker-v2-m3` 单库基线（Public `0.06177` / Private `0.08260`）。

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
- **主要瓶颈**：将 ~1,500 字长案情直接压缩为单个 1024 维向量会稀释多维度法律争议点（LawOnly R@100 仅 `10.5%`），且 175,933 条法条中大量冷门行政条例会稀释核心法典排名。

---

## V1.5：德语翻译 Query + BGE-M3 双语 Hybrid（`laws_de.csv`）

复用 V1 缓存的 `laws_de.csv` BGE-M3 向量，使用 [`queries_de.csv`](queries_de.csv) 德语翻译版 Query 重新编码并检索（[`run_bge_m3_de_on_colab.py`](run_bge_m3_de_on_colab.py)），同时测试德语单语与 EN+DE 双语融合。

### 实验结果（语料库：`laws_de.csv`）

| 策略 | 最优 K | `val.csv` Overall Macro F1 | `val.csv` LawOnly F1 | `val.csv` LawOnly R@100 | Kaggle Public LB | Kaggle Private LB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DE Dense Only** | 15 | `0.0414` | `0.0591` | `0.1033` | — | — |
| **DE Sparse Only** | 5 | `0.0839` | **`0.1208`** | `0.2036` | — | — |
| **DE Hybrid Linear (0.65D+0.35S)** | 40 | `0.0771` | `0.0909` | `0.2673` | — | — |
| **DE Hybrid Linear (0.50D+0.50S)** | 30 | `0.0779` | `0.0944` | `0.2470` | — | — |
| **DE Hybrid RRF (0.6D+0.4S)** | 15 | `0.0532` | `0.0713` | `0.1610` | — | — |
| **EN+DE Bilingual Hybrid** (`0.45D_de+0.35S_de+0.15D_en+0.05S_en`) | **30** | **`0.0890`** | `0.1078` | **`0.2673`** | **`0.06266`** | **`0.06614`** |

- **即使 BGE-M3 原生支持 100+ 语言，翻译到目标语料同语种（德语）依然带来质变**：Dense 提升 +45%（`0.0286` → `0.0414`），Sparse（本质为 token ID 精确点积）暴涨 **近 10 倍**（`0.0087` → `0.0839`），双语融合使 `val.csv` Macro F1 翻倍（`0.0438` → `0.0890`），Kaggle Public LB 几乎翻倍（`0.03213` → `0.06266`）。

---

## V2：BGE-M3 粗排 Top-150 + `bge-reranker-v2-m3` Cross-Encoder 精排（`laws_de.csv`）

在 Colab L4 上使用 V1.5 双语 Hybrid 召回每题 Top-150 候选法条，再用 **`BAAI/bge-reranker-v2-m3`** 对 `(query_de, law_text)` 做 Cross-Encoder 精排，对比纯重排、重排+粗排加权融合以及动态 Sigmoid 概率阈值截断（[`run_bge_m3_rerank_on_colab.py`](run_bge_m3_rerank_on_colab.py)）。

### 实验结果（语料库：`laws_de.csv`）

| 策略 | 参数 | `val.csv` Overall Macro F1 | `val.csv` LawOnly F1 | `val.csv` LawOnly R@20 / R@100 | Kaggle Public LB | Kaggle Private LB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Reranker Only (`bge-reranker-v2-m3`)** | `K=15` | `0.0915` | `0.1172` | `0.1362 / 0.2460` | — | — |
| **Dynamic Sigmoid Threshold** | `t=0.10` (`avg_K=21.2`) | `0.0793` | `0.0957` | — | — | — |
| **Reranker + Retriever Blend (0.75 / 0.25)** | **`K=20`** | **`0.0955`** | **`0.1175`** | **`0.1598 / 0.2693`** | **`0.06177`** | **`0.08260`** |

- **Cross-Encoder 精排显著提升 Private LB**：在仅查 `laws_de.csv` 的前提下，`val.csv` Macro F1 进一步升至 `0.0955`，Kaggle Private LB 从 `0.06614` 跃升至 **`0.08260`（+24.9%）**。

---

## V3：全链路融合（关键词+实体 ∪ 向量双语 Hybrid → 统一 Rerank → 实体先验 + 自适应截断，`laws_de.csv`）

对比 V0.6 E1（`K=3`）与 V2（`K=20`）在 `test.csv` 上的预测发现，两路平均每题重合仅 `1.02 / 3.0`，且 **19/40 题完全零重合**，互补性极强。因此构建端到端四阶段融合流水线（Colab L4 脚本 [`run_fusion_v3_on_colab.py`](run_fusion_v3_on_colab.py) + 本地秒级调参脚本 [`fuse_candidates_local.py`](fuse_candidates_local.py)，完整并集特征缓存在 [`fusion_v3_candidates.json.gz`](fusion_v3_candidates.json.gz)）：

1. **双路并集召回**：`V1.5 BGE-M3 EN+DE Top-150 ∪ V0.6 BM25-Word+Char4 Top-100 ∪ 全部显式 Citation 命中`（每题 ~220 条候选，`val` LawOnly Recall 上限提升至 **`0.3062`**）；
2. **统一 Cross-Encoder 精排**：用 `BAAI/bge-reranker-v2-m3` 对整个并集池统一打分；
3. **低自由度多信号融合**：`0.45 * rr_norm + 0.15 * bge_norm + 0.20 * bm25_norm + 0.15 * code_score + 0.65 * cit_score`；
4. **锚点 + 自适应比例截断**：无条件保留强显式法条锚点（`cit_score >= 0.90`），其余按相对非锚点最高分比例 `ratio=0.75` 动态截断（`min_k=3, max_k=15`），破解高置信题要低 K 保 Precision、纯语义题要高 K 保 Recall 的矛盾。

### 实验结果（语料库：`laws_de.csv`）

| 策略 | 参数 | `val.csv` Overall Macro F1 | `val.csv` LawOnly F1 | `val.csv` LawOnly R@20 / R@100 | Kaggle Public LB | Kaggle Private LB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Union + Reranker Only** | `K=20` | `0.0890` | `0.1109` | `0.1503 / 0.2319` | — | — |
| **F2. RRF + 实体先验** | `K=10` | `0.1076` | `0.1424` | `0.1571 / 0.2638` | — | — |
| **F3. Rerank 概率 + 词法 + 实体** | `K=12` | `0.1231` | `0.1579` | `0.1827 / 0.2829` | — | — |
| **F1. 线性分数融合 + 实体先验（固定 K）** | `K=4` | `0.1267` | **`0.1704`** | `0.1794 / 0.2779` | `0.10444` | `0.09253` |
| **F1 + 自适应比例截断（`ratio=0.75`）** | **`avg_K=12.3`** | **`0.1295`** | `0.1639` | — | **`0.12108`** | **`0.10736`** |

- **双榜突破 `0.10+`**：仅查 `laws_de.csv` 单库，Public LB 从 `0.09223` 跃升至 **`0.12108`（+31.3%）**，Private LB 从 `0.09069` 跃升至 **`0.10736`（+18.4%）**，`val` CV 与 Public / Private LB 严格同向递增。
- 下一步提分重点：**接入占 30%~40% 金标的 `court_considerations.csv` 判例库（借助 Google Drive 持久化语料与向量索引）+ Query 法律争议拆解**。

---

## V5.5：双向法条-案例图检索器（三级法条归因 + 非自引权威度 + M5 2-hop BGE + M6 反向 BGer）

针对判例库 `court_considerations.csv`（247.6 万段 / 17.86 万独立案件）的两大结构痛点——① **分段导致 52.8% 金标段本身不提法条**（法条多在前段/同章出现）；② **15.5%（38.4 万段）`E. A/B/C/D/I/II/III` 叙事段在 `train+val` 159 条金标中出现率为 0%**——构建了完整轻量的双向异构图资产：

1. **三级法条归因 + 叙事段剥离**（[`build_court_statute_attribution.py`](build_court_statute_attribution.py) → `court_paragraph_statutes_v1.csv.gz`, 23.5 MB）：建索引时扫描全案（含 39,284 条带法条的叙事段），输出时硬过滤叙事段，保留 209.2 万实质段并按 `Direct (1.0) > Section (0.65) > Decision (0.30)` 恢复三级法条标签（有法条标签段落覆盖率从 **43.3% → 99.6%**）。
2. **归一化非自引权威度**（[`count_case_citations.py`](count_case_citations.py) → `court_case_citations_v1.csv.gz`, 0.85 MB）：统一归一化 `BGE/ATF/DTF`、现代 `BGer`、旧式点号 `BGer` 与 `EVG` 案号并剥离尾部日期/`E.`，剔除 56,130 个自引段落后统计每案他案被引数 `citing_decisions`。发现极强金标先验：**全库 48.4% BGer 零被引，而 `val` 金标 BGer 93.3% ≥1 被引（中位数 6 vs 全库 1）；`val` 金标 BGE 100% 被引（中位数 129 vs 全库 24）**。
3. **M5 正向 2-hop BGE 共引**（[`build_bge_2hop_cocitation.py`](build_bge_2hop_cocitation.py) → `statute_bge_2hop_v1.pkl`, 9.2 MB）：抽取同段 `Statute → BGE 案件/精确 E. x.y 段落` 共引边并用特异度 `co_cnt / (in_deg + 15)` 压制万能程序 hub，补回修法前老 BGE（如 `BGE 132 I 21`、`BGE 131 III 209 E. 5`）。
4. **M6 反向 BGE → BGer 共引**（[`build_bger_reverse_cocitation.py`](build_bger_reverse_cocitation.py) → `bge_to_bger_reverse_v1.pkl`, 10.1 MB）：用 M5 排出的 Top-80 锚点 BGE 反推引用它们的 BGer 实质段，并与 M5 BGE 池配额合池。

### 纯图检索消融（零向量模型，`val.csv` 102 条判例：69 BGE + 33 BGer）

| 阶段 / 方法 | Oracle `val` R@1k | Oracle `val` R@5k | Oracle `val` MedRank | Real V3 Top-20 `val` R@1k | Real V3 Top-20 `val` R@5k |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `M0`：仅本段直连 | 15.7% | 24.5% | 4,497 | — | — |
| `M2`：全案平权继承 | 13.7% | 17.6% | 21,125 | — | — |
| `M3`：三级层次归因（去叙事段） | 16.7% | 28.4% | 12,070 | 6.9% | 15.7% |
| `M4e`：`M3` + `log1p(auth)` + 剪 0-BGer | 22.5% | 38.2% | 4,114 | 10.8% | 23.5% |
| `M5b`：`M4e` + 2-hop BGE（案件+精确段） | 52.9% | 61.8% | 444 | 33.3% | 44.1% |
| **`M5+M6` 配额合池（BGE 2k + BGer 3k）** | — | **74.5%**（BGE 85.5% / BGer 51.5%） | BGE **117** / BGer **2,147** | — | **56.9%**（BGE 58.0% / BGer 54.5%） |

### 端到端融合与 Kaggle LB 验证（[`fuse_v5_with_graph_local.py`](fuse_v5_with_graph_local.py)）

在沿用旧 V5 候选池（`court_v5_all_candidates.json.gz`，不重跑 Colab）的前提下，仅过滤叙事段（`val` 566 条 / `test` 2,660 条）并融合 `M5+M6` 图特征 + Top-1 高置信 M5 BGE 注入：

| 版本 | `val` Court F1@5 | `val` Court R@10 | `val` Overall Macro F1 | Kaggle Public LB | **Kaggle Private LB** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| V3 Laws-Only (`adaptive ratio=0.75`) | — | — | `0.1295` | `0.12108` | `0.10736` |
| V4 Laws + Court (`court_K=3`, 无图) | `0.0605` | `0.0529` | `0.1412` | `0.11467` | `0.10949` |
| **V5 + M5/M6 双向图融合（`submission_v5_graph.csv`）** | **`0.1148`** | **`0.1880`** | **`0.1473`** | `0.11200` | **`0.12068`** |

- **Private LB 创历史新高 `0.12068`（+0.01119 vs V4 / +0.01332 vs V3）**。
- **下一阶段核心目标**：**攻克上游“精确返回法条”瓶颈**（只要给对法条，图检索器已经能把判例 R@5k 拉到 74.5%，而当前 V3 预测法条 `LawOnly R@100` 仅 ~30.6%）：
  1. **正向精查 `laws_de.csv`**：利用核心法典先验（`val` 100% 金标仅占 7.3% 语料，`train` 仅占 21.8%）+ LLM 法律争议拆解/条文定向检索，大幅提升核心法条 Precision & Recall；
  2. **反向“以案找法”**：直接用案情检索判例库命中同类判例，再利用判例正文与法条共现图反推准确法条号（补齐题干未明说的实体法条 + 配套程序法条），再接回 `M5+M6` 双向图检索器形成正向飞轮。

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
