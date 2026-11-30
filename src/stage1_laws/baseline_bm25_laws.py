"""Pure BM25 Baseline (No Neural Embeddings / No BGE) over laws_de.csv.

Compares three traditional tokenization strategies using an exact, fast
inverted-index Okapi BM25 implementation (pure Python + NumPy, zero external
NLP dependencies, 100% offline-compatible):
  1. BM25-Word (Basic): lowercase alphanumeric regex tokenization.
  2. BM25-Word+Norm+Stem: diacritic folding, DE/EN stopword removal, light stemming.
  3. BM25-Word+Char4: normalized word tokens + character 4-grams (handles German
     compounds and cross-lingual English-German cognates).

Evaluates on:
  - val.csv (10 English queries -> German laws_de.csv, apples-to-apples with BGE-M3)
  - train.csv (1,139 German queries -> German laws_de.csv, monolingual reference)

Generates submission_bm25_laws.csv on test.csv using the best val.csv strategy.
"""

from __future__ import annotations

import math
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from eval_metrics import evaluate_ranked_predictions, sweep_top_k


def resolve_data_dir() -> Path:
    candidates = [
        Path("/kaggle/input/llm-agentic-legal-information-retrieval"),
        Path("/kaggle/input/competitions/llm-agentic-legal-information-retrieval"),
        Path("data"),
    ]
    for p in candidates:
        if (p / "laws_de.csv").exists():
            return p
    raise FileNotFoundError(f"Could not find laws_de.csv in {[str(c) for c in candidates]}")


DATA_DIR = resolve_data_dir()
TOP_N_CANDIDATES = 100
BM25_K1 = 1.5
BM25_B = 0.75

# Common German & English stopwords (traditional IR stopword list)
STOPWORDS = frozenset(
    {
        # German
        "der", "die", "das", "den", "dem", "des", "ein", "eine", "einer", "einem", "einen", "eines",
        "und", "oder", "aber", "nicht", "noch", "nur", "auch", "als", "wie", "bei", "bis", "durch",
        "fuer", "fur", "gegen", "in", "im", "ins", "mit", "nach", "ohne", "seit", "ueber", "uber",
        "um", "unter", "von", "vom", "vor", "waehrend", "wahrend", "wegen", "zu", "zum", "zur",
        "aus", "auf", "an", "am", "ab", "es", "er", "sie", "wir", "ihr", "ich", "man", "sich",
        "ist", "sind", "war", "waren", "wird", "werden", "wurde", "wurden", "hat", "haben",
        "hatte", "hatten", "kann", "koennen", "konnen", "muss", "muessen", "mussen", "soll",
        "sollen", "darf", "duerfen", "durfen", "sein", "seine", "seiner", "seinem", "seinen",
        "ihre", "ihrer", "ihrem", "ihren", "diese", "dieser", "diesem", "diesen", "dieses",
        "welche", "welcher", "welchem", "welchen", "welches", "alle", "aller", "allem", "allen",
        "so", "da", "dann", "wenn", "weil", "dass", "ob", "falls", "soweit", "sowie", "bzw",
        # English
        "the", "a", "an", "and", "or", "but", "not", "no", "nor", "of", "to", "in", "on", "at",
        "by", "for", "with", "from", "as", "into", "about", "after", "before", "between", "under",
        "over", "through", "during", "without", "within", "is", "are", "was", "were", "be",
        "been", "being", "has", "have", "had", "do", "does", "did", "will", "would", "shall",
        "should", "may", "might", "can", "could", "must", "that", "this", "these", "those",
        "which", "who", "whom", "whose", "what", "where", "when", "why", "how", "if", "whether",
        "than", "then", "so", "such", "its", "it", "he", "him", "his", "she", "her", "they",
        "them", "their", "we", "our", "you", "your", "any", "all", "each", "other", "more",
        "most", "some", "also", "only", "both", "very", "there", "here",
    }
)

WORD_RE = re.compile(r"[0-9a-zäöüßéèêàâîïôûç]+")
ASCII_WORD_RE = re.compile(r"[0-9a-z]+")

# Lightweight suffix list for German & English (ordered longest-first)
LIGHT_SUFFIXES = (
    "ungen", "lichkeiten", "keiten", "heiten", "schaften", "ationen",
    "ung", "lich", "keit", "heit", "schaft", "ation", "tion", "ment",
    "ische", "ischen", "ischer", "isches", "isch",
    "ende", "enden", "ender", "endes",
    "ern", "ern", "ers", "ing", "ies", "ied", "ness", "able", "ible",
    "en", "er", "es", "em", "ed", "ly", "al",
    "e", "n", "s",
)


def fold_ascii(text: str) -> str:
    text = text.lower().replace("ß", "ss")
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def light_stem(token: str) -> str:
    if len(token) <= 4 or token.isdigit():
        return token
    for suf in LIGHT_SUFFIXES:
        if token.endswith(suf) and len(token) - len(suf) >= 4:
            return token[: -len(suf)]
    return token


def tokenize_basic(text: str) -> list[str]:
    """Method 1: Basic lowercase alphanumeric regex tokenization."""
    return WORD_RE.findall(text.lower())


def tokenize_norm_stem(text: str) -> list[str]:
    """Method 2: Diacritic folding + stopword removal + light suffix stemming."""
    tokens = ASCII_WORD_RE.findall(fold_ascii(text))
    return [light_stem(t) for t in tokens if len(t) >= 2 and t not in STOPWORDS]


def tokenize_word_and_char4(text: str) -> list[str]:
    """Method 3: Normalized words + word-internal character 4-grams."""
    raw = ASCII_WORD_RE.findall(fold_ascii(text))
    out: list[str] = []
    for t in raw:
        if len(t) < 2 or t in STOPWORDS:
            continue
        out.append(light_stem(t))
        if len(t) >= 5 and not t.isdigit():
            # Add character 4-grams prefixed with '#' to keep namespace separate
            for i in range(len(t) - 3):
                out.append("#" + t[i : i + 4])
    return out


class FastBM25:
    """Exact Okapi BM25 using a NumPy-backed inverted index."""

    def __init__(
        self,
        tokenizer: Callable[[str], list[str]],
        k1: float = BM25_K1,
        b: float = BM25_B,
        min_df: int = 1,
        max_df_ratio: float = 0.8,
    ):
        self.tokenizer = tokenizer
        self.k1 = k1
        self.b = b
        self.min_df = min_df
        self.max_df_ratio = max_df_ratio

        self.n_docs = 0
        self.avgdl = 0.0
        self.idf: dict[str, float] = {}
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def fit(self, corpus: list[str]) -> "FastBM25":
        t0 = time.perf_counter()
        self.n_docs = len(corpus)
        doc_lens = np.empty(self.n_docs, dtype=np.float32)

        raw_doc_ids: dict[str, list[int]] = defaultdict(list)
        raw_tfs: dict[str, list[int]] = defaultdict(list)

        for doc_id, text in enumerate(corpus):
            tokens = self.tokenizer(text)
            doc_lens[doc_id] = len(tokens)
            if not tokens:
                continue
            counts = Counter(tokens)
            for term, tf in counts.items():
                raw_doc_ids[term].append(doc_id)
                raw_tfs[term].append(tf)

        self.avgdl = float(doc_lens.mean()) if self.n_docs > 0 else 0.0
        max_df = int(self.n_docs * self.max_df_ratio)
        k1 = self.k1
        b = self.b
        dl_norm = k1 * (1.0 - b + b * (doc_lens / max(self.avgdl, 1e-8)))

        self.idf.clear()
        self.postings.clear()
        total_postings = 0

        for term, d_list in raw_doc_ids.items():
            df = len(d_list)
            if df < self.min_df or df > max_df:
                continue
            d_arr = np.asarray(d_list, dtype=np.int32)
            tf_arr = np.asarray(raw_tfs[term], dtype=np.float32)
            # Precompute BM25 TF component * IDF for fast query-time accumulation
            idf_val = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            weight_arr = (idf_val * tf_arr * (k1 + 1.0)) / (tf_arr + dl_norm[d_arr])
            self.idf[term] = idf_val
            self.postings[term] = (d_arr, weight_arr.astype(np.float32))
            total_postings += df

        elapsed = time.perf_counter() - t0
        print(
            f"  Indexed {self.n_docs:,} docs | vocab={len(self.postings):,} | "
            f"postings={total_postings:,} | avgdl={self.avgdl:.1f} | {elapsed:.2f}s"
        )
        return self

    def search(
        self,
        queries: list[str],
        query_ids: list[str],
        citations: list[str],
        top_n: int = TOP_N_CANDIDATES,
    ) -> dict[str, list[str]]:
        t0 = time.perf_counter()
        ranked: dict[str, list[str]] = {}
        scores = np.zeros(self.n_docs, dtype=np.float32)

        for qid, qtext in zip(query_ids, queries):
            scores.fill(0.0)
            q_counts = Counter(self.tokenizer(qtext))
            for term, qtf in q_counts.items():
                posting = self.postings.get(term)
                if posting is None:
                    continue
                d_arr, w_arr = posting
                if qtf == 1:
                    scores[d_arr] += w_arr
                else:
                    scores[d_arr] += qtf * w_arr

            idx = np.argpartition(scores, -top_n)[-top_n:]
            idx = idx[np.argsort(scores[idx])[::-1]]
            ranked[str(qid)] = [citations[j] for j in idx]

        elapsed = time.perf_counter() - t0
        print(f"  Scored {len(queries):,} queries in {elapsed:.2f}s ({elapsed/max(len(queries),1)*1000:.1f} ms/query)")
        return ranked


def build_law_texts(laws_df: pd.DataFrame) -> list[str]:
    citations = laws_df["citation"].fillna("").astype(str).tolist()
    titles = laws_df["title"].fillna("").astype(str).tolist()
    texts = laws_df["text"].fillna("").astype(str).tolist()
    return [f"{c} | {t}\n{txt}" for c, t, txt in zip(citations, titles, texts)]


def main():
    print(f"DATA_DIR={DATA_DIR}")
    laws_df = pd.read_csv(DATA_DIR / "laws_de.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    citations = laws_df["citation"].astype(str).tolist()
    law_citation_set = set(citations)
    law_texts = build_law_texts(laws_df)

    val_qids = val_df["query_id"].astype(str).tolist()
    val_queries = val_df["query"].astype(str).tolist()

    train_qids = train_df["query_id"].astype(str).tolist()
    train_queries = train_df["query"].astype(str).tolist()

    test_qids = test_df["query_id"].astype(str).tolist()
    test_queries = test_df["query"].astype(str).tolist()

    methods = [
        ("BM25-Word (Basic Regex)", tokenize_basic, 1, 0.8),
        ("BM25-Word+Norm+Stem", tokenize_norm_stem, 1, 0.8),
        ("BM25-Word+Char4", tokenize_word_and_char4, 2, 0.5),
    ]

    best_name = None
    best_model = None
    best_k = 15
    best_val_f1 = -1.0
    summary_rows = []

    for name, tok_fn, min_df, max_df_ratio in methods:
        print(f"\n{'=' * 70}")
        print(f"Building index: {name}")
        model = FastBM25(
            tokenizer=tok_fn,
            k1=BM25_K1,
            b=BM25_B,
            min_df=min_df,
            max_df_ratio=max_df_ratio,
        ).fit(law_texts)

        # 1. Evaluate on val.csv (English -> German, apples-to-apples with BGE-M3)
        print(f"\n[VAL - English->German, N={len(val_df)}] Searching ...")
        val_ranked = model.search(val_queries, val_qids, citations, top_n=TOP_N_CANDIDATES)
        val_k, val_m = sweep_top_k(
            val_df, val_ranked, law_citation_set=law_citation_set, name=f"{name} [VAL]"
        )
        evaluate_ranked_predictions(
            val_df, val_ranked, top_k=val_k, law_citation_set=law_citation_set, name=f"{name} [VAL]"
        )

        # 2. Evaluate on train.csv (German -> German, monolingual reference)
        print(f"\n[TRAIN - German->German, N={len(train_df)}] Searching ...")
        train_ranked = model.search(train_queries, train_qids, citations, top_n=TOP_N_CANDIDATES)
        train_k, train_m = sweep_top_k(
            train_df, train_ranked, law_citation_set=law_citation_set, name=f"{name} [TRAIN]"
        )
        evaluate_ranked_predictions(
            train_df,
            train_ranked,
            top_k=train_k,
            law_citation_set=law_citation_set,
            name=f"{name} [TRAIN]",
        )

        summary_rows.append(
            {
                "method": name,
                "val_best_k": val_k,
                "val_macro_f1": val_m["macro_f1"],
                "val_law_f1": val_m["law_f1"],
                "val_r20": val_m["recall@20"],
                "val_r100": val_m["recall@100"],
                "val_law_r100": val_m["law_recall@100"],
                "train_best_k": train_k,
                "train_macro_f1": train_m["macro_f1"],
                "train_law_f1": train_m["law_f1"],
                "train_r20": train_m["recall@20"],
                "train_r100": train_m["recall@100"],
                "train_law_r100": train_m["law_recall@100"],
            }
        )

        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_k = val_k
            best_name = name
            best_model = model

    print(f"\n{'=' * 70}")
    print("SUMMARY TABLE (laws_de.csv)")
    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n>>> Best on val.csv: {best_name} | top_k={best_k} | Macro F1={best_val_f1:.4f}")

    # Generate submission on test.csv using best val.csv BM25 variant
    assert best_model is not None
    print(f"\nScoring test.csv ({len(test_df)} queries) with {best_name} ...")
    test_ranked = best_model.search(test_queries, test_qids, citations, top_n=TOP_N_CANDIDATES)
    sub = pd.DataFrame(
        {
            "query_id": test_qids,
            "predicted_citations": [";".join(test_ranked[qid][:best_k]) for qid in test_qids],
        }
    )
    sub_path = Path("submission_bm25_laws.csv")
    sub.to_csv(sub_path, index=False)
    print(f"Saved {sub_path} with shape={sub.shape}")
    print(sub.head(3))


if __name__ == "__main__":
    main()
