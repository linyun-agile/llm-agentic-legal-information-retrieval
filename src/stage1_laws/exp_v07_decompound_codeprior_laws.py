"""V0.7 Experiment: German Decompounding + Core-Code Prior + OOF Law-Code Classifier over laws_de.csv.

Strict leak-free ablation study against V0.6 (baseline_bm25_de_entity_laws.py):
  - All train.csv evaluations for Core-Code Prior and Law-Code Classifier use 5-fold Out-of-Fold (OOF).
  - Evaluates both ALL queries and the NO-EXPLICIT-CITATION & NO-EXPLICIT-CODE subset
    on train.csv (N=1,139 / 780) and val_de (N=10 / 4).
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_bm25_de_entity_laws import (
    CODE_TOKEN_RE,
    EXPLICIT_CIT_RE,
    STATUTE_NAME_TO_CODE,
    CitationEntityIndex,
    LawCodeEntityIndex,
    search_doc_ids,
)
from baseline_bm25_laws import (
    ASCII_WORD_RE,
    BM25_B,
    BM25_K1,
    DATA_DIR,
    STOPWORDS,
    TOP_N_CANDIDATES,
    FastBM25,
    build_law_texts,
    fold_ascii,
    light_stem,
    tokenize_word_and_char4,
)
from eval_metrics import evaluate_ranked_predictions, parse_citations

QUERIES_DE_PATH = Path("queries_de.csv")

# Fixed STATUTE_NAME_TO_CODE matching fold_ascii (ä->a, ö->o, ü->u)
STATUTE_NAME_TO_CODE_FIXED: dict[str, str] = {
    k.replace("ue", "u").replace("oe", "o").replace("ae", "a"): v
    for k, v in STATUTE_NAME_TO_CODE.items()
}

# Stopword/fragment blacklist for German compound splitting
DECOMP_BAD_PARTS = STOPWORDS | frozenset(
    {
        "lich", "keit", "heit", "schaft", "ung", "ungen", "isch", "ische", "ischen",
        "ende", "enden", "aber", "auch", "oder", "dass", "mehr", "sehr", "dies", "alle",
        "kann", "muss", "soll", "darf", "will", "nicht", "kein", "sich", "hier", "dort",
        "dann", "wenn", "weil", "falls", "sowie", "uber", "unter", "durch", "gegen",
        "ohne", "nach", "fuer", "fur", "vor", "art", "abs", "satz", "ziff", "lit",
        "einer", "einem", "einen", "eines", "eine", "sein", "seine", "ihre", "diese",
        "welche", "wurde", "wird", "werden", "haben", "hatte", "waren", "sind", "beim",
    }
)

ALPHA_4_RE = re.compile(r"[a-z]{4,}")


class GermanDecompounder:
    """Corpus-driven German compound word splitter using DP over laws_de.csv vocabulary."""

    def __init__(self, texts: list[str], min_df: int = 8):
        t0 = time.perf_counter()
        df: Counter[str] = Counter()
        for txt in texts:
            toks = set(ALPHA_4_RE.findall(fold_ascii(txt)))
            df.update(toks)

        self.lex: dict[str, int] = {
            w: c for w, c in df.items() if c >= min_df and w not in DECOMP_BAD_PARTS
        }
        self.stem_df: Counter[str] = Counter()
        for w, c in self.lex.items():
            st = light_stem(w)
            if len(st) >= 4 and st not in DECOMP_BAD_PARTS:
                self.stem_df[st] += c

        self._cache: dict[str, list[str]] = {}
        elapsed = time.perf_counter() - t0
        print(f"  [GermanDecompounder] Lexicon={len(self.lex):,} words (built in {elapsed:.2f}s)")

    def _part_score(self, p: str) -> float:
        if len(p) < 4 or p in DECOMP_BAD_PARTS:
            return 0.0
        c = self.lex.get(p, 0)
        if c == 0 and len(p) >= 4:
            # Handle nouns that drop trailing -e in compounds (e.g., Miet-vertrag -> miete)
            c = self.lex.get(p + "e", 0)
        if c == 0:
            c = self.stem_df.get(light_stem(p), 0)
        return float(c)

    def split(self, word: str) -> list[str]:
        """Split a folded alphabetic German word into constituent morphemes (DP, up to 3 parts)."""
        if len(word) < 8 or not word.isalpha():
            return []
        cached = self._cache.get(word)
        if cached is not None:
            return cached

        n = len(word)
        # Try 2-way split first (fast & covers 95% of compounds), then recurse once on parts >= 10
        parts = self._split_recursive(word, depth=0)
        if len(parts) <= 1:
            self._cache[word] = []
            return []
        self._cache[word] = parts
        return parts

    def _split_recursive(self, w: str, depth: int) -> list[str]:
        n = len(w)
        if n < 8 or depth >= 2:
            return [w]
        best = None
        best_score = 0.0
        for i in range(4, n - 3):
            left = w[:i]
            l_sc = self._part_score(left)
            if l_sc <= 0.0:
                continue
            for fuge in ("", "s", "es", "n", "en", "er", "e"):
                j = i + len(fuge)
                if n - j < 4:
                    continue
                right = w[j:]
                r_sc = self._part_score(right)
                if r_sc <= 0.0:
                    continue
                # Geometric mean frequency (Koehn & Knight 2003)
                sc = math.sqrt(l_sc * r_sc)
                if sc > best_score:
                    best_score = sc
                    best = (left, right)
        if best is None:
            return [w]
        left, right = best
        out_l = self._split_recursive(left, depth + 1) if len(left) >= 10 else [left]
        out_r = self._split_recursive(right, depth + 1) if len(right) >= 10 else [right]
        return out_l + out_r

    def tokenize_word_and_decomp(self, text: str) -> list[str]:
        """Normalized stemmed words + decompounded German morpheme stems (in same namespace!)."""
        raw = ASCII_WORD_RE.findall(fold_ascii(text))
        out: list[str] = []
        for t in raw:
            if len(t) < 2 or t in STOPWORDS:
                continue
            st = light_stem(t)
            out.append(st)
            if len(t) >= 8 and t.isalpha():
                parts = self.split(t)
                for p in parts:
                    pst = light_stem(p)
                    if len(pst) >= 4 and pst not in DECOMP_BAD_PARTS and pst != st:
                        out.append(pst)
        return out


class FixedLawCodeEntityIndex(LawCodeEntityIndex):
    """LawCodeEntityIndex with fixed fold_ascii keys in STATUTE_NAME_TO_CODE."""

    def extract_codes(self, query: str) -> dict[str, float]:
        found: dict[str, float] = {}
        for tok in CODE_TOKEN_RE.findall(query):
            if tok in self.valid_codes:
                found[tok] = max(found.get(tok, 0.0), 1.0)
        q_folded = fold_ascii(query)
        for phrase, code in STATUTE_NAME_TO_CODE_FIXED.items():
            if code in self.valid_codes and phrase in q_folded:
                found[code] = max(found.get(code, 0.0), 0.7)
        return found


class DualRidgeLawCodeClassifier:
    """Multi-label L2-regularized Dual Ridge classifier predicting Swiss law codes from query text.

    Pure NumPy, trains in <0.1s per fold, zero external ML dependencies.
    """

    def __init__(self, tokenizer, min_code_count: int = 3, lam: float = 2.0):
        self.tokenizer = tokenizer
        self.min_code_count = min_code_count
        self.lam = lam
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.codes: list[str] = []
        self.X_train: np.ndarray | None = None
        self.dual_weights: np.ndarray | None = None  # (N_train, N_codes)
        self.code_prior: dict[str, float] = {}

    def _vectorize(self, texts: list[str], fit: bool = False) -> np.ndarray:
        tok_lists = [self.tokenizer(t) for t in texts]
        if fit:
            df = Counter()
            for toks in tok_lists:
                df.update(set(toks))
            n = len(texts)
            kept = [w for w, c in df.items() if c >= 2 and c <= int(0.6 * n)]
            self.vocab = {w: i for i, w in enumerate(kept)}
            self.idf = np.array(
                [math.log((n + 1.0) / (df[w] + 1.0)) + 1.0 for w in kept],
                dtype=np.float32,
            )

        X = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for i, toks in enumerate(tok_lists):
            cnt = Counter(toks)
            for w, tf in cnt.items():
                j = self.vocab.get(w)
                if j is not None:
                    X[i, j] = (1.0 + math.log(tf)) * self.idf[j]
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        X /= norms
        return X

    def fit(self, queries: list[str], gold_law_code_sets: list[set[str]]) -> "DualRidgeLawCodeClassifier":
        # 1. Core-Code Prior: smoothed log-frequency over all training queries
        code_counts = Counter()
        for cs in gold_law_code_sets:
            code_counts.update(cs)
        max_c = max(code_counts.values()) if code_counts else 1
        self.code_prior = {
            c: math.log1p(cnt) / math.log1p(max_c) for c, cnt in code_counts.items()
        }

        # 2. Multi-label targets for codes appearing >= min_code_count times
        self.codes = [c for c, cnt in code_counts.most_common() if cnt >= self.min_code_count]
        code_to_idx = {c: i for i, c in enumerate(self.codes)}

        X = self._vectorize(queries, fit=True)
        Y = np.zeros((len(queries), len(self.codes)), dtype=np.float32)
        for i, cs in enumerate(gold_law_code_sets):
            for c in cs:
                j = code_to_idx.get(c)
                if j is not None:
                    Y[i, j] = 1.0

        # Dual Ridge: (X X^T + lam * I) A = Y
        K = X @ X.T
        K[np.diag_indices_from(K)] += self.lam
        A = np.linalg.solve(K, Y).astype(np.float32)

        self.X_train = X
        self.dual_weights = A
        return self

    def predict(self, queries: list[str], top_m: int = 8) -> list[dict[str, float]]:
        """Return per-query dict of {code: predicted_score} (clipped to [0, 1], top_m codes)."""
        Xq = self._vectorize(queries, fit=False)
        scores = (Xq @ self.X_train.T) @ self.dual_weights  # (N_q, N_codes)
        out: list[dict[str, float]] = []
        for row in scores:
            idx = np.argsort(row)[::-1][:top_m]
            d: dict[str, float] = {}
            for j in idx:
                val = float(row[j])
                if val > 0.05:
                    d[self.codes[j]] = min(1.0, val)
            out.append(d)
        return out


def extract_gold_law_codes(df: pd.DataFrame, law_citation_set: set[str]) -> list[set[str]]:
    out = []
    for cell in df["gold_citations"]:
        cits = parse_citations(cell)
        codes = {c.split()[-1] for c in cits if c in law_citation_set and c.split()}
        out.append(codes)
    return out


def is_no_explicit_query(qtext: str, cit_index: CitationEntityIndex, valid_codes: set[str]) -> bool:
    cit_hits, _ = cit_index.extract_and_score(qtext)
    if cit_hits:
        return False
    for tok in CODE_TOKEN_RE.findall(qtext):
        if tok in valid_codes:
            return False
    return True


def fuse_scores(
    char4_ranked: dict[str, list[int]],
    decomp_ranked: dict[str, list[int]] | None,
    queries: list[str],
    qids: list[str],
    citations: list[str],
    doc_codes: list[str],
    cit_index: CitationEntityIndex,
    code_index: LawCodeEntityIndex,
    code_priors: list[dict[str, float]] | None,
    pred_codes_list: list[dict[str, float]] | None,
    w_char4: float = 1.0,
    w_decomp: float = 0.0,
    w_explicit_code: float = 0.012,
    w_cit: float = 0.06,
    w_prior: float = 0.0,
    w_clf: float = 0.0,
    rrf_k: int = 60,
    top_n: int = TOP_N_CANDIDATES,
) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for idx_q, (qid, qtext) in enumerate(zip(qids, queries)):
        scores: dict[int, float] = defaultdict(float)

        if w_char4 > 0:
            for rank, doc_id in enumerate(char4_ranked[qid], start=1):
                scores[doc_id] += w_char4 / (rrf_k + rank)

        if w_decomp > 0 and decomp_ranked is not None:
            for rank, doc_id in enumerate(decomp_ranked[qid], start=1):
                scores[doc_id] += w_decomp / (rrf_k + rank)

        if w_explicit_code > 0:
            q_codes = code_index.extract_codes(qtext)
            if q_codes:
                for doc_id in list(scores.keys()):
                    c = doc_codes[doc_id]
                    if c in q_codes:
                        scores[doc_id] += w_explicit_code * q_codes[c]

        if w_prior > 0 and code_priors is not None:
            prior_map = code_priors[idx_q]
            for doc_id in list(scores.keys()):
                p = prior_map.get(doc_codes[doc_id], 0.0)
                if p > 0:
                    scores[doc_id] += w_prior * p

        if w_clf > 0 and pred_codes_list is not None:
            clf_map = pred_codes_list[idx_q]
            if clf_map:
                for doc_id in list(scores.keys()):
                    s = clf_map.get(doc_codes[doc_id], 0.0)
                    if s > 0:
                        scores[doc_id] += w_clf * s

        if w_cit > 0:
            cit_hits, _ = cit_index.extract_and_score(qtext)
            for doc_id, strength in cit_hits.items():
                scores[doc_id] += w_cit * strength

        ranked_ids = sorted(scores.keys(), key=lambda d: scores[d], reverse=True)[:top_n]
        out[qid] = [citations[d] for d in ranked_ids]
    return out


def eval_summary(
    df: pd.DataFrame,
    ranked: dict[str, list[str]],
    law_citation_set: set[str],
    top_k: int = 5,
) -> dict[str, float]:
    return evaluate_ranked_predictions(
        df, ranked, top_k=top_k, law_citation_set=law_citation_set, verbose=False
    )


def main() -> None:
    print("Loading data...")
    laws_df = pd.read_csv(DATA_DIR / "laws_de.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    q_de_df = pd.read_csv(QUERIES_DE_PATH)
    de_map = dict(zip(q_de_df["query_id"].astype(str), q_de_df["query_de"].astype(str)))

    citations = laws_df["citation"].astype(str).tolist()
    doc_codes = [c.strip().split()[-1] if c.strip() else "" for c in citations]
    law_citation_set = set(citations)
    law_texts = build_law_texts(laws_df)

    val_qids = val_df["query_id"].astype(str).tolist()
    val_queries_de = [de_map[qid] for qid in val_qids]

    train_qids = train_df["query_id"].astype(str).tolist()
    train_queries = train_df["query"].astype(str).tolist()

    # Build entity indexes (v0.6 original vs fixed ue/oe)
    print("\n[1/5] Building LawCode & Citation Entity Indexes...")
    code_index_orig = LawCodeEntityIndex(citations)
    code_index_fixed = FixedLawCodeEntityIndex(citations)
    cit_index = CitationEntityIndex(citations, code_index_orig.valid_codes)

    # Identify NO-EXPLICIT subsets (strict: no explicit citation AND no explicit code abbreviation)
    train_noexp_mask = [
        is_no_explicit_query(q, cit_index, code_index_orig.valid_codes) for q in train_queries
    ]
    val_noexp_mask = [
        is_no_explicit_query(q, cit_index, code_index_orig.valid_codes) for q in val_queries_de
    ]
    train_noexp_df = train_df[train_noexp_mask].reset_index(drop=True)
    val_noexp_df = val_df[val_noexp_mask].reset_index(drop=True)
    print(
        f"  No-explicit subsets: train={len(train_noexp_df)}/{len(train_df)}, "
        f"val={len(val_noexp_df)}/{len(val_df)}"
    )

    # Build German Decompounder
    print("\n[2/5] Building Corpus-Driven German Decompounder & BM25 Indexes...")
    decompounder = GermanDecompounder(law_texts, min_df=8)

    bm25_char4 = FastBM25(
        tokenizer=tokenize_word_and_char4, k1=BM25_K1, b=BM25_B, min_df=2, max_df_ratio=0.5
    ).fit(law_texts)

    bm25_decomp = FastBM25(
        tokenizer=decompounder.tokenize_word_and_decomp,
        k1=BM25_K1,
        b=BM25_B,
        min_df=2,
        max_df_ratio=0.5,
    ).fit(law_texts)

    print("\n[3/5] Retrieving Top-300 candidates for train & val_de...")
    val_char4 = search_doc_ids(bm25_char4, val_queries_de, val_qids, top_n=300)
    val_decomp = search_doc_ids(bm25_decomp, val_queries_de, val_qids, top_n=300)

    train_char4 = search_doc_ids(bm25_char4, train_queries, train_qids, top_n=300)
    train_decomp = search_doc_ids(bm25_decomp, train_queries, train_qids, top_n=300)

    # 5-fold OOF Core-Code Prior + Dual Ridge Law-Code Classifier on train.csv
    print("\n[4/5] Training 5-Fold OOF Law-Code Classifier & Core-Code Prior (leak-free)...")
    train_gold_codes = extract_gold_law_codes(train_df, law_citation_set)
    val_gold_codes = extract_gold_law_codes(val_df, law_citation_set)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(train_df))
    folds = np.array_split(perm, 5)

    train_oof_priors: list[dict[str, float]] = [{} for _ in range(len(train_df))]
    train_oof_preds: list[dict[str, float]] = [{} for _ in range(len(train_df))]

    top1_hits, top3_hits, top5_hits, n_with_law = 0, 0, 0, 0
    for f_idx, val_idx in enumerate(folds):
        val_set = set(val_idx.tolist())
        tr_idx = [i for i in range(len(train_df)) if i not in val_set]
        tr_q = [train_queries[i] for i in tr_idx]
        tr_y = [train_gold_codes[i] for i in tr_idx]
        va_q = [train_queries[i] for i in val_idx]

        clf = DualRidgeLawCodeClassifier(
            tokenizer=decompounder.tokenize_word_and_decomp, min_code_count=3, lam=2.0
        ).fit(tr_q, tr_y)
        preds = clf.predict(va_q, top_m=10)
        for i_orig, p_dict in zip(val_idx, preds):
            train_oof_priors[i_orig] = clf.code_prior
            train_oof_preds[i_orig] = p_dict
            if train_gold_codes[i_orig]:
                n_with_law += 1
                ranked_c = list(p_dict.keys())
                if ranked_c[:1] and (set(ranked_c[:1]) & train_gold_codes[i_orig]):
                    top1_hits += 1
                if set(ranked_c[:3]) & train_gold_codes[i_orig]:
                    top3_hits += 1
                if set(ranked_c[:5]) & train_gold_codes[i_orig]:
                    top5_hits += 1

    print(
        f"  [Train 5-fold OOF Law-Code Classifier] Code Hit@1={top1_hits/n_with_law:.3f} | "
        f"Hit@3={top3_hits/n_with_law:.3f} | Hit@5={top5_hits/n_with_law:.3f} (N={n_with_law})"
    )

    # Fit on full train for val_de
    full_clf = DualRidgeLawCodeClassifier(
        tokenizer=decompounder.tokenize_word_and_decomp, min_code_count=3, lam=2.0
    ).fit(train_queries, train_gold_codes)
    val_preds = full_clf.predict(val_queries_de, top_m=10)
    val_priors = [full_clf.code_prior for _ in range(len(val_df))]

    print("\n  [VAL_DE No-Explicit Queries: Predicted Law Codes vs Gold Law Codes]")
    for i, is_ne in enumerate(val_noexp_mask):
        if is_ne:
            top_p = [(c, round(s, 2)) for c, s in list(val_preds[i].items())[:5]]
            print(f"    {val_qids[i]} | Gold={sorted(val_gold_codes[i])} | Pred={top_p}")

    # [5/5] Controlled Ablation Table
    print("\n[5/5] Running Controlled Ablations...")
    configs = [
        # (name, code_idx, w_char4, w_decomp, w_exp_code, w_cit, w_prior, w_clf)
        ("B0. V0.6 Baseline (Char4 + OrigCode + Cit)", code_index_orig, 1.0, 0.0, 0.012, 0.06, 0.0, 0.0),
        ("B1. Fix ue/oe bug in STATUTE_NAME_TO_CODE", code_index_fixed, 1.0, 0.0, 0.012, 0.06, 0.0, 0.0),
        ("B2a. Decomp-BM25 ONLY (replace Char4)", code_index_fixed, 0.0, 1.0, 0.012, 0.06, 0.0, 0.0),
        ("B2b. Char4 + Decomp-BM25 (RRF 1.0+1.0)", code_index_fixed, 1.0, 1.0, 0.012, 0.06, 0.0, 0.0),
        ("B3. B1 + Core-Code Prior (0.008)", code_index_fixed, 1.0, 0.0, 0.012, 0.06, 0.008, 0.0),
        ("B4. B1 + OOF Law-Code Clf (0.018)", code_index_fixed, 1.0, 0.0, 0.012, 0.06, 0.0, 0.018),
        ("B5a. Char4+Decomp + Prior(0.008) + Clf(0.018)", code_index_fixed, 1.0, 1.0, 0.012, 0.06, 0.008, 0.018),
        ("B5b. Char4+Decomp + Prior(0.008) + Clf(0.025)", code_index_fixed, 1.0, 1.0, 0.012, 0.06, 0.008, 0.025),
        ("B5c. Decomp ONLY + Prior(0.008) + Clf(0.020)", code_index_fixed, 0.0, 1.0, 0.012, 0.06, 0.008, 0.020),
    ]

    header = (
        f"{'Config':46s} | "
        f"{'Tr-ALL F1@5':>11s} {'Tr-ALL R@100':>12s} | "
        f"{'Tr-NoExp F1@5':>13s} {'Tr-NoExp R@100':>14s} | "
        f"{'Val-ALL F1@3':>12s} {'Val-NoExp F1@5':>14s} {'Val-NoExp R@100':>15s}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))

    for name, cidx, wc4, wdc, w_ec, w_ci, w_pr, w_cl in configs:
        tr_ranked = fuse_scores(
            train_char4, train_decomp, train_queries, train_qids, citations, doc_codes,
            cit_index, cidx, train_oof_priors, train_oof_preds,
            w_char4=wc4, w_decomp=wdc, w_explicit_code=w_ec, w_cit=w_ci, w_prior=w_pr, w_clf=w_cl,
        )
        va_ranked = fuse_scores(
            val_char4, val_decomp, val_queries_de, val_qids, citations, doc_codes,
            cit_index, cidx, val_priors, val_preds,
            w_char4=wc4, w_decomp=wdc, w_explicit_code=w_ec, w_cit=w_ci, w_prior=w_pr, w_clf=w_cl,
        )

        m_tr_all = eval_summary(train_df, tr_ranked, law_citation_set, top_k=5)
        m_tr_ne = eval_summary(train_noexp_df, tr_ranked, law_citation_set, top_k=5)
        m_va_all = eval_summary(val_df, va_ranked, law_citation_set, top_k=3)
        m_va_ne = eval_summary(val_noexp_df, va_ranked, law_citation_set, top_k=5)

        print(
            f"{name:46s} | "
            f"{m_tr_all['macro_f1']:11.4f} {m_tr_all['law_recall@100']:12.4f} | "
            f"{m_tr_ne['macro_f1']:13.4f} {m_tr_ne['law_recall@100']:14.4f} | "
            f"{m_va_all['macro_f1']:12.4f} {m_va_ne['macro_f1']:14.4f} {m_va_ne['law_recall@100']:15.4f}"
        )

    print("=" * len(header))


if __name__ == "__main__":
    main()
