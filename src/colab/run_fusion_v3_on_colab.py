"""V3 Full-Pipeline Fusion (Colab L4 / Kaggle GPU):
  Stage 1A: V1.5 EN+DE Bilingual BGE-M3 Hybrid Retrieval (Top-150, reuses cache_bge_m3)
  Stage 1B: V0.6 E1 Keyword + Entity Retrieval (BM25-Word+Char4 Top-100 + LawCode + Citation)
  Stage 1C: Union Candidate Pool (BGE Top-150 U BM25 Top-100 U All Explicit Citation Hits)
  Stage 2:  Unified Cross-Encoder Reranking (BAAI/bge-reranker-v2-m3) over entire Union Pool
  Stage 3:  Export compressed candidate features (`fusion_v3_candidates.json.gz`) for <1s local CPU tuning
  Stage 4:  Run multi-signal fusion ablations on val.csv and export `submission_fusion_v3_laws.csv`

Required files in working directory (`/content` on Colab, or repo root locally):
  - data/laws_de.csv, data/val.csv, data/test.csv
  - queries_de.csv
  - baseline_bge_m3_laws.py, baseline_bm25_laws.py, baseline_bm25_de_entity_laws.py
  - eval_metrics.py, fuse_candidates_local.py
"""

from __future__ import annotations

import gc
import gzip
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

# Auto-switch to /content when running on Colab with /content/data present
if Path("/content/data/laws_de.csv").exists():
    os.chdir("/content")
    if "/content" not in sys.path:
        sys.path.insert(0, "/content")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from baseline_bge_m3_laws import (
    DATA_DIR,
    MODEL_PATH,
    QUERY_MAX_LEN,
    OfflineBGEM3,
    build_law_texts as build_bge_law_texts,
    encode_or_load_laws,
    minmax_per_query,
)
from baseline_bm25_de_entity_laws import (
    CitationEntityIndex,
    LawCodeEntityIndex,
)
from baseline_bm25_laws import (
    BM25_B,
    BM25_K1,
    FastBM25,
    build_law_texts as build_bm25_law_texts,
    tokenize_word_and_char4,
)
from fuse_candidates_local import run_evaluation_and_export

RERANKER_NAME = "BAAI/bge-reranker-v2-m3"
BGE_TOP_N = 150
BM25_TOP_N = 100
RERANK_BATCH_SIZE = 64
RERANK_MAX_LEN = 1024
CANDIDATES_OUT = Path("fusion_v3_candidates.json.gz")
SUBMISSION_OUT = Path("submission_fusion_v3_laws.csv")


class CrossEncoderReranker:
    def __init__(self, model_name: str = RERANKER_NAME):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.dtype = torch.float32
        print(f"Loading Reranker {model_name} on {self.device} ({self.dtype}) ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        try:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, dtype=self.dtype
            )
        except TypeError:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, torch_dtype=self.dtype
            )
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def score_pairs(
        self, pairs: list[tuple[str, str]], batch_size: int = RERANK_BATCH_SIZE
    ) -> np.ndarray:
        scores = np.empty(len(pairs), dtype=np.float32)
        t0 = time.perf_counter()
        for start in range(0, len(pairs), batch_size):
            end = min(start + batch_size, len(pairs))
            batch = pairs[start:end]
            enc = self.tokenizer(
                [q for q, _ in batch],
                [d for _, d in batch],
                padding=True,
                truncation=True,
                max_length=RERANK_MAX_LEN,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            logits = self.model(**enc).logits.squeeze(-1).float()
            scores[start:end] = logits.cpu().numpy()
        elapsed = time.perf_counter() - t0
        print(f"  Reranked {len(pairs):,} pairs in {elapsed:.1f}s ({len(pairs)/max(elapsed,1e-6):.1f} pairs/s)")
        return scores


def score_bm25_for_split(
    model: FastBM25,
    queries: list[str],
    qids: list[str],
    top_n: int = BM25_TOP_N,
) -> tuple[dict[str, list[int]], dict[str, np.ndarray]]:
    """Return top_n doc_ids and full raw BM25 score vectors per query."""
    t0 = time.perf_counter()
    top_ids: dict[str, list[int]] = {}
    full_scores: dict[str, np.ndarray] = {}

    for qid, qtext in zip(qids, queries):
        scores = np.zeros(model.n_docs, dtype=np.float32)
        q_counts = Counter(model.tokenizer(qtext))
        for term, qtf in q_counts.items():
            posting = model.postings.get(term)
            if posting is None:
                continue
            d_arr, w_arr = posting
            if qtf == 1:
                scores[d_arr] += w_arr
            else:
                scores[d_arr] += qtf * w_arr

        idx = np.argpartition(scores, -top_n)[-top_n:]
        idx = idx[np.argsort(scores[idx])[::-1]]
        top_ids[qid] = [int(j) for j in idx if scores[j] > 0]
        full_scores[qid] = scores

    elapsed = time.perf_counter() - t0
    print(f"  BM25 scored {len(queries)} queries in {elapsed:.2f}s")
    return top_ids, full_scores


def build_union_candidates(
    qids: list[str],
    queries_de: list[str],
    bge_score_mat: np.ndarray,
    bm25_top_ids: dict[str, list[int]],
    bm25_full_scores: dict[str, np.ndarray],
    citations: list[str],
    doc_codes: list[str],
    code_index: LawCodeEntityIndex,
    cit_index: CitationEntityIndex,
    bge_top_n: int = BGE_TOP_N,
) -> dict[str, list[dict[str, Any]]]:
    """Build per-query union candidate pool with all Stage-1 features attached."""
    union_map: dict[str, list[dict[str, Any]]] = {}
    sizes = []

    for i, (qid, q_de) in enumerate(zip(qids, queries_de)):
        bge_row = bge_score_mat[i]
        bge_idx = np.argpartition(bge_row, -bge_top_n)[-bge_top_n:]
        bge_idx = bge_idx[np.argsort(bge_row[bge_idx])[::-1]]
        bge_rank_map = {int(d): r for r, d in enumerate(bge_idx, start=1)}

        bm25_list = bm25_top_ids[qid]
        bm25_rank_map = {int(d): r for r, d in enumerate(bm25_list, start=1)}
        bm25_row = bm25_full_scores[qid]

        q_codes = code_index.extract_codes(q_de)
        cit_hits, _ = cit_index.extract_and_score(q_de)

        # Union of BGE Top-150, BM25 Top-100, and ALL explicit Citation hits
        pool_ids: list[int] = []
        seen: set[int] = set()
        for d in list(bge_idx) + bm25_list + list(cit_hits.keys()):
            di = int(d)
            if di not in seen:
                seen.add(di)
                pool_ids.append(di)

        sizes.append(len(pool_ids))
        recs: list[dict[str, Any]] = []
        for d in pool_ids:
            code = doc_codes[d]
            recs.append(
                {
                    "doc_id": d,
                    "citation": citations[d],
                    "in_bge": d in bge_rank_map,
                    "in_bm25": d in bm25_rank_map,
                    "bge_rank": bge_rank_map.get(d, 0),
                    "bge_score": round(float(bge_row[d]), 6),
                    "bm25_rank": bm25_rank_map.get(d, 0),
                    "bm25_score": round(float(bm25_row[d]), 6),
                    "code_score": round(float(q_codes.get(code, 0.0)), 4),
                    "cit_score": round(float(cit_hits.get(d, 0.0)), 4),
                }
            )
        union_map[qid] = recs

    print(
        f"  Built union pools for {len(qids)} queries | "
        f"avg_size={np.mean(sizes):.1f} (min={min(sizes)}, max={max(sizes)})"
    )
    return union_map


def attach_reranker_scores(
    reranker: CrossEncoderReranker,
    qids: list[str],
    queries_de: list[str],
    union_map: dict[str, list[dict[str, Any]]],
    law_texts: list[str],
) -> None:
    pairs: list[tuple[str, str]] = []
    offsets: list[tuple[str, int, int]] = []
    for qid, q_de in zip(qids, queries_de):
        start = len(pairs)
        for rec in union_map[qid]:
            pairs.append((q_de, law_texts[rec["doc_id"]]))
        offsets.append((qid, start, len(pairs)))

    logits = reranker.score_pairs(pairs)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    for qid, start, end in offsets:
        q_logits = logits[start:end]
        q_probs = probs[start:end]
        for rec, lg, pr in zip(union_map[qid], q_logits, q_probs):
            rec["rerank_logit"] = round(float(lg), 6)
            rec["rerank_prob"] = round(float(pr), 6)


def main():
    t_total = time.perf_counter()
    print(f"CWD={Path.cwd()} | DATA_DIR={DATA_DIR}")

    laws_df = pd.read_csv(DATA_DIR / "laws_de.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    qde_df = pd.read_csv(Path("queries_de.csv"))
    qde_map = dict(zip(qde_df["query_id"].astype(str), qde_df["query_de"].astype(str)))

    val_qids = val_df["query_id"].astype(str).tolist()
    test_qids = test_df["query_id"].astype(str).tolist()
    val_en = val_df["query"].astype(str).tolist()
    test_en = test_df["query"].astype(str).tolist()
    val_de = [qde_map[qid] for qid in val_qids]
    test_de = [qde_map[qid] for qid in test_qids]

    citations = laws_df["citation"].astype(str).tolist()
    doc_codes = [c.strip().split()[-1] if c.strip() else "" for c in citations]
    bge_law_texts = build_bge_law_texts(laws_df)

    # ------------------------------------------------------------------
    # Stage 1A: V1.5 EN+DE Bilingual BGE-M3 Hybrid Retrieval
    # ------------------------------------------------------------------
    print("\n[Stage 1A] BGE-M3 EN+DE Bilingual Hybrid Retrieval ...")
    encoder = OfflineBGEM3(MODEL_PATH)
    law_dense, law_sparse = encode_or_load_laws(encoder, laws_df)

    val_de_d, val_de_s = encoder.encode(val_de, batch_size=8, max_length=QUERY_MAX_LEN)
    val_en_d, val_en_s = encoder.encode(val_en, batch_size=8, max_length=QUERY_MAX_LEN)
    test_de_d, test_de_s = encoder.encode(test_de, batch_size=8, max_length=QUERY_MAX_LEN)
    test_en_d, test_en_s = encoder.encode(test_en, batch_size=8, max_length=QUERY_MAX_LEN)

    val_bge_scores = (
        0.45 * minmax_per_query(val_de_d.astype(np.float32) @ law_dense.T)
        + 0.35 * minmax_per_query((val_de_s @ law_sparse.T).toarray())
        + 0.15 * minmax_per_query(val_en_d.astype(np.float32) @ law_dense.T)
        + 0.05 * minmax_per_query((val_en_s @ law_sparse.T).toarray())
    ).astype(np.float32)

    test_bge_scores = (
        0.45 * minmax_per_query(test_de_d.astype(np.float32) @ law_dense.T)
        + 0.35 * minmax_per_query((test_de_s @ law_sparse.T).toarray())
        + 0.15 * minmax_per_query(test_en_d.astype(np.float32) @ law_dense.T)
        + 0.05 * minmax_per_query((test_en_s @ law_sparse.T).toarray())
    ).astype(np.float32)

    # Free BGE-M3 VRAM before BM25 + Reranker
    del encoder, law_dense, law_sparse
    del val_de_d, val_de_s, val_en_d, val_en_s, test_de_d, test_de_s, test_en_d, test_en_s
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 1B: V0.6 E1 Keyword (BM25-Word+Char4) + Legal Entity Indexes
    # ------------------------------------------------------------------
    print("\n[Stage 1B] Building LawCode, Citation & BM25-Word+Char4 Indexes ...")
    code_index = LawCodeEntityIndex(citations)
    cit_index = CitationEntityIndex(citations, code_index.valid_codes)

    bm25_law_texts = build_bm25_law_texts(laws_df)
    bm25_model = FastBM25(
        tokenizer=tokenize_word_and_char4,
        k1=BM25_K1,
        b=BM25_B,
        min_df=2,
        max_df_ratio=0.5,
    ).fit(bm25_law_texts)

    val_bm25_top, val_bm25_full = score_bm25_for_split(bm25_model, val_de, val_qids, top_n=BM25_TOP_N)
    test_bm25_top, test_bm25_full = score_bm25_for_split(bm25_model, test_de, test_qids, top_n=BM25_TOP_N)

    # ------------------------------------------------------------------
    # Stage 1C: Build Union Candidate Pools
    # ------------------------------------------------------------------
    print("\n[Stage 1C] Building Union Candidate Pools (BGE Top-150 U BM25 Top-100 U Citations) ...")
    val_union = build_union_candidates(
        val_qids, val_de, val_bge_scores, val_bm25_top, val_bm25_full,
        citations, doc_codes, code_index, cit_index, bge_top_n=BGE_TOP_N,
    )
    test_union = build_union_candidates(
        test_qids, test_de, test_bge_scores, test_bm25_top, test_bm25_full,
        citations, doc_codes, code_index, cit_index, bge_top_n=BGE_TOP_N,
    )

    # Free large CPU arrays before Reranker
    del bm25_model, bm25_law_texts, val_bge_scores, test_bge_scores, val_bm25_full, test_bm25_full
    gc.collect()

    # ------------------------------------------------------------------
    # Stage 2: Unified Cross-Encoder Reranking over Union Pool
    # ------------------------------------------------------------------
    print("\n[Stage 2] Unified Cross-Encoder Reranking (BAAI/bge-reranker-v2-m3) ...")
    reranker = CrossEncoderReranker(RERANKER_NAME)
    attach_reranker_scores(reranker, val_qids, val_de, val_union, bge_law_texts)
    attach_reranker_scores(reranker, test_qids, test_de, test_union, bge_law_texts)

    # ------------------------------------------------------------------
    # Stage 3: Save compressed candidate features for local CPU tuning
    # ------------------------------------------------------------------
    payload = {
        "meta": {
            "bge_top_n": BGE_TOP_N,
            "bm25_top_n": BM25_TOP_N,
            "reranker": RERANKER_NAME,
            "n_val": len(val_qids),
            "n_test": len(test_qids),
        },
        "val": val_union,
        "test": test_union,
    }
    with gzip.open(CANDIDATES_OUT, "wt", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    size_mb = CANDIDATES_OUT.stat().st_size / (1024 * 1024)
    print(f"\n[Stage 3] Saved {CANDIDATES_OUT} ({size_mb:.2f} MB) for fast local CPU tuning.")

    # ------------------------------------------------------------------
    # Stage 4: Run Fusion Ablations & Generate Submission
    # ------------------------------------------------------------------
    print("\n[Stage 4] Running Fusion Ablations & Generating Submission ...")
    run_evaluation_and_export(
        data=payload,
        data_dir=DATA_DIR,
        out_path=SUBMISSION_OUT,
    )

    print(f"\nAll done in {time.perf_counter() - t_total:.1f}s!")


if __name__ == "__main__":
    main()
