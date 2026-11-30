"""V3.5 Full-Pipeline Clean-Corpus Laws Retrieval & Reranking on Colab GPU (L4 / T4 / A100).

Upgrades V3 (`run_fusion_v3_on_colab.py`) with every validated V0.7 / V0.8 improvement:
  Stage 0:  Noise Masking on laws_de.csv (53,130 noise rows = 30.2% dropped before retrieval:
            N1 giant technical ordinances + N1b pure numeric SR codes + N2 repealed/empty
            + N3 enactment/transitional boilerplate; explicit citation hits never dropped).
  Stage 1A: Clean BGE-M3 EN+DE Bilingual Hybrid Retrieval (Top-150 from clean 122,803 laws;
            reuses `cache_bge_m3` or Google Drive cache automatically).
  Stage 1B: Clean-Corpus Dual BM25 (BM25-Word+Char4 + German Decompounding BM25-Word+Decomp)
            + Fixed ue/oe LawCodeEntityIndex + CitationEntityIndex
            + DualRidge Law-Code Classifier & Core-Code Prior trained on train.csv.
  Stage 1C: Expanded Clean Union Pool:
            Clean BGE Top-150 U Clean BM25-Char4 Top-100 U Clean BM25-Decomp Top-100
            U Clean V0.7-CodePrior-Clf Top-100 U All Explicit Citation Hits.
  Stage 2:  Unified Cross-Encoder Reranking (BAAI/bge-reranker-v2-m3) over full Union Pool.
  Stage 3:  Export `fusion_v35_clean_candidates.json.gz` (local + Google Drive backup).
  Stage 4:  Evaluate on val.csv (ALL & No-Explicit) and export `submission_v35_clean_laws.csv`.

Usage on Colab:
  !python run_fusion_v35_clean_on_colab.py
"""

from __future__ import annotations

import gc
import gzip
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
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

from baseline_bge_m3_laws import (
    CACHE_DIR,
    DATA_DIR,
    MODEL_PATH,
    QUERY_MAX_LEN,
    OfflineBGEM3,
    build_law_texts as build_bge_law_texts,
    encode_or_load_laws,
    minmax_per_query,
)
from baseline_bm25_de_entity_laws import CitationEntityIndex
from baseline_bm25_laws import (
    BM25_B,
    BM25_K1,
    FastBM25,
    build_law_texts as build_bm25_law_texts,
    tokenize_word_and_char4,
)
from eval_metrics import evaluate_ranked_predictions, parse_citations, prf1
from exp_v07_decompound_codeprior_laws import (
    DualRidgeLawCodeClassifier,
    FixedLawCodeEntityIndex,
    GermanDecompounder,
    extract_gold_law_codes,
    is_no_explicit_query,
)
from exp_v08_noise_filter_laws import classify_noise_flags
from fuse_candidates_local import _minmax, _positive_minmax, select_adaptive
from run_fusion_v3_on_colab import CrossEncoderReranker, attach_reranker_scores

RERANKER_NAME = "BAAI/bge-reranker-v2-m3"
BGE_TOP_N = 150
BM25_TOP_N = 100
DECOMP_TOP_N = 100
V07_TOP_N = 100

CANDIDATES_OUT = Path("fusion_v35_clean_candidates.json.gz")
SUBMISSION_OUT = Path("submission_v35_clean_laws.csv")

DRIVE_ROOT = Path("/content/drive/MyDrive/Kaggle_Legal_IR_AgentEval")
DRIVE_EMB_LAWS = DRIVE_ROOT / "embeddings" / "laws_de_bge_m3"
DRIVE_OUT = DRIVE_ROOT / "outputs"


def sync_laws_cache_from_drive() -> None:
    """If local cache_bge_m3 is empty and Drive has cached laws_de embeddings, symlink/copy them."""
    if not DRIVE_EMB_LAWS.exists():
        return
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for fn in ("laws_dense_fp16.npy", "laws_sparse.npz"):
        src = DRIVE_EMB_LAWS / fn
        dst = CACHE_DIR / fn
        if src.exists() and not dst.exists():
            print(f"  [Drive Cache] Linking {src} -> {dst}")
            try:
                dst.symlink_to(src)
            except OSError:
                shutil.copy2(src, dst)


def backup_laws_cache_to_drive() -> None:
    """Persist laws_de BGE-M3 embeddings to Drive if Drive is mounted."""
    if not DRIVE_ROOT.exists():
        return
    DRIVE_EMB_LAWS.mkdir(parents=True, exist_ok=True)
    for fn in ("laws_dense_fp16.npy", "laws_sparse.npz"):
        src = CACHE_DIR / fn
        dst = DRIVE_EMB_LAWS / fn
        if src.exists() and not dst.exists():
            print(f"  [Drive Cache] Backing up {src} -> {dst}")
            shutil.copy2(src, dst)


def score_clean_bm25(
    model: FastBM25,
    clean_idx: np.ndarray,
    n_total_docs: int,
    queries: list[str],
    qids: list[str],
    top_n: int = 100,
) -> tuple[dict[str, list[int]], dict[str, np.ndarray]]:
    """Score clean-corpus BM25 and map doc_ids back to original laws_de.csv indices."""
    t0 = time.perf_counter()
    top_ids: dict[str, list[int]] = {}
    full_scores: dict[str, np.ndarray] = {}

    for qid, qtext in zip(qids, queries):
        scores_c = np.zeros(model.n_docs, dtype=np.float32)
        q_counts = Counter(model.tokenizer(qtext))
        for term, qtf in q_counts.items():
            posting = model.postings.get(term)
            if posting is None:
                continue
            d_arr, w_arr = posting
            if qtf == 1:
                scores_c[d_arr] += w_arr
            else:
                scores_c[d_arr] += qtf * w_arr

        idx = np.argpartition(scores_c, -top_n)[-top_n:]
        idx = idx[np.argsort(scores_c[idx])[::-1]]
        top_ids[qid] = [int(clean_idx[j]) for j in idx if scores_c[j] > 0]

        full_vec = np.zeros(n_total_docs, dtype=np.float32)
        full_vec[clean_idx] = scores_c
        full_scores[qid] = full_vec

    elapsed = time.perf_counter() - t0
    print(f"  Scored {len(queries)} queries in {elapsed:.2f}s")
    return top_ids, full_scores


def build_v07_boosted_top_ids(
    qids: list[str],
    queries_de: list[str],
    char4_top: dict[str, list[int]],
    decomp_top: dict[str, list[int]],
    doc_codes: list[str],
    code_index: FixedLawCodeEntityIndex,
    code_prior: dict[str, float],
    clf_preds: dict[str, dict[str, float]],
    top_n: int = V07_TOP_N,
    rrf_k: int = 60,
) -> dict[str, list[int]]:
    """Compute V0.7 (Char4 + Decomp + Gated Prior + Clf) Top-N candidates per query."""
    out: dict[str, list[int]] = {}
    for qid, q_de in zip(qids, queries_de):
        scores: dict[int, float] = defaultdict(float)
        for r, d in enumerate(char4_top[qid], start=1):
            scores[d] += 1.0 / (rrf_k + r)
        for r, d in enumerate(decomp_top[qid], start=1):
            scores[d] += 1.0 / (rrf_k + r)

        q_codes = code_index.extract_codes(q_de)
        has_exp = any(v >= 0.99 for v in q_codes.values())
        clf_map = clf_preds.get(qid, {})

        for d in list(scores.keys()):
            c = doc_codes[d]
            if c in q_codes:
                scores[d] += 0.012 * q_codes[c]
            if not has_exp:
                scores[d] += 0.008 * code_prior.get(c, 0.0)
                scores[d] += 0.025 * clf_map.get(c, 0.0)

        ranked = sorted(scores.keys(), key=lambda d: scores[d], reverse=True)[:top_n]
        out[qid] = ranked
    return out


def build_clean_union_candidates(
    qids: list[str],
    queries_de: list[str],
    bge_score_mat: np.ndarray,
    noise_mask: np.ndarray,
    char4_top: dict[str, list[int]],
    char4_full: dict[str, np.ndarray],
    decomp_top: dict[str, list[int]],
    decomp_full: dict[str, np.ndarray],
    v07_top: dict[str, list[int]],
    citations: list[str],
    doc_codes: list[str],
    code_index: FixedLawCodeEntityIndex,
    cit_index: CitationEntityIndex,
    code_prior: dict[str, float],
    clf_preds: dict[str, dict[str, float]],
    bge_top_n: int = BGE_TOP_N,
) -> dict[str, list[dict[str, Any]]]:
    union_map: dict[str, list[dict[str, Any]]] = {}
    sizes = []

    for i, (qid, q_de) in enumerate(zip(qids, queries_de)):
        q_codes = code_index.extract_codes(q_de)
        has_exp_code = any(v >= 0.99 for v in q_codes.values())
        cit_hits, _ = cit_index.extract_and_score(q_de)
        clf_map = clf_preds.get(qid, {})

        # Mask noise docs out of BGE-M3 Top-150 (never mask explicit citation hits)
        bge_row_raw = bge_score_mat[i]
        bge_row_masked = np.where(noise_mask, -1e9, bge_row_raw)
        for d_cit in cit_hits:
            bge_row_masked[d_cit] = bge_row_raw[d_cit]

        bge_idx = np.argpartition(bge_row_masked, -bge_top_n)[-bge_top_n:]
        bge_idx = bge_idx[np.argsort(bge_row_masked[bge_idx])[::-1]]
        bge_rank_map = {int(d): r for r, d in enumerate(bge_idx, start=1)}

        c4_list = char4_top[qid]
        c4_rank_map = {int(d): r for r, d in enumerate(c4_list, start=1)}
        c4_row = char4_full[qid]

        dc_list = decomp_top[qid]
        dc_rank_map = {int(d): r for r, d in enumerate(dc_list, start=1)}
        dc_row = decomp_full[qid]

        v07_list = v07_top[qid]

        pool_ids: list[int] = []
        seen: set[int] = set()
        for d in list(bge_idx) + c4_list + dc_list + v07_list + list(cit_hits.keys()):
            di = int(d)
            if di not in seen:
                seen.add(di)
                pool_ids.append(di)

        sizes.append(len(pool_ids))
        recs: list[dict[str, Any]] = []
        for d in pool_ids:
            c = doc_codes[d]
            recs.append(
                {
                    "doc_id": d,
                    "citation": citations[d],
                    "in_bge": d in bge_rank_map,
                    "in_bm25": d in c4_rank_map,
                    "in_decomp": d in dc_rank_map,
                    "bge_rank": bge_rank_map.get(d, 0),
                    "bge_score": round(float(bge_row_raw[d]), 6),
                    "bm25_rank": c4_rank_map.get(d, 0),
                    "bm25_score": round(float(c4_row[d]), 6),
                    "decomp_rank": dc_rank_map.get(d, 0),
                    "decomp_score": round(float(dc_row[d]), 6),
                    "code_score": round(float(q_codes.get(c, 0.0)), 4),
                    "cit_score": round(float(cit_hits.get(d, 0.0)), 4),
                    "code_prior": round(float(code_prior.get(c, 0.0)), 4),
                    "clf_score": round(float(clf_map.get(c, 0.0)), 4),
                    "has_explicit_code": has_exp_code,
                }
            )
        union_map[qid] = recs

    print(
        f"  Built clean union pools for {len(qids)} queries | "
        f"avg_size={np.mean(sizes):.1f} (min={min(sizes)}, max={max(sizes)})"
    )
    return union_map


def score_v35_split(
    split_data: dict[str, list[dict[str, Any]]],
    w_rr: float = 0.45,
    w_bge: float = 0.15,
    w_bm25: float = 0.12,
    w_decomp: float = 0.08,
    w_code: float = 0.15,
    w_cit: float = 0.65,
    w_prior: float = 0.10,
    w_clf: float = 0.35,
) -> dict[str, list[dict[str, Any]]]:
    ranked_out: dict[str, list[dict[str, Any]]] = {}
    for qid, items in split_data.items():
        if not items:
            ranked_out[qid] = []
            continue
        rr_logits = np.array([it["rerank_logit"] for it in items], dtype=np.float32)
        bge_s = np.array([it["bge_score"] for it in items], dtype=np.float32)
        bm25_s = np.array([it["bm25_score"] for it in items], dtype=np.float32)
        decomp_s = np.array([it["decomp_score"] for it in items], dtype=np.float32)
        code_s = np.array([it["code_score"] for it in items], dtype=np.float32)
        cit_s = np.array([it["cit_score"] for it in items], dtype=np.float32)
        prior_s = np.array([it["code_prior"] for it in items], dtype=np.float32)
        clf_s = np.array([it["clf_score"] for it in items], dtype=np.float32)

        gate = 0.0 if items[0].get("has_explicit_code", False) else 1.0
        fused = (
            w_rr * _minmax(rr_logits)
            + w_bge * _minmax(bge_s)
            + w_bm25 * _positive_minmax(bm25_s)
            + w_decomp * _positive_minmax(decomp_s)
            + w_code * code_s
            + w_cit * cit_s
            + gate * (w_prior * prior_s + w_clf * clf_s)
        )
        order = np.argsort(fused)[::-1]
        scored = []
        for idx in order:
            rec = dict(items[int(idx)])
            rec["fused_score"] = float(fused[int(idx)])
            scored.append(rec)
        ranked_out[qid] = scored
    return ranked_out


def main() -> None:
    t_total = time.perf_counter()
    print(f"CWD={Path.cwd()} | DATA_DIR={DATA_DIR}")

    laws_df = pd.read_csv(DATA_DIR / "laws_de.csv")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    qde_df = pd.read_csv(Path("queries_de.csv"))
    qde_map = dict(zip(qde_df["query_id"].astype(str), qde_df["query_de"].astype(str)))

    val_qids = val_df["query_id"].astype(str).tolist()
    test_qids = test_df["query_id"].astype(str).tolist()
    val_en = val_df["query"].astype(str).tolist()
    test_en = test_df["query"].astype(str).tolist()
    val_de = [qde_map[q] for q in val_qids]
    test_de = [qde_map[q] for q in test_qids]

    citations = laws_df["citation"].astype(str).tolist()
    doc_codes = [c.strip().split()[-1] if c.strip() else "" for c in citations]
    law_citation_set = set(citations)
    bge_law_texts = build_bge_law_texts(laws_df)
    bm25_law_texts = build_bm25_law_texts(laws_df)

    # ------------------------------------------------------------------
    # Stage 0: Noise Masking (N1 + N1b PureNumericSR + N2 + N3)
    # ------------------------------------------------------------------
    print("\n[Stage 0] Computing Noise Mask (N1 + PureNumericSR + N2 + N3) ...")
    flags = classify_noise_flags(laws_df)
    noise_mask = flags["n1_giant"] | flags["n1_numsr"] | flags["n2_empty"] | flags["n3_boiler"]
    clean_idx = np.where(~noise_mask)[0]
    print(
        f"  Total laws={len(laws_df):,} | Noise masked={int(noise_mask.sum()):,} "
        f"({noise_mask.mean()*100:.2f}%) | Clean laws={len(clean_idx):,}"
    )

    # ------------------------------------------------------------------
    # Stage 1A: Clean BGE-M3 EN+DE Bilingual Hybrid Retrieval
    # ------------------------------------------------------------------
    print("\n[Stage 1A] BGE-M3 EN+DE Bilingual Hybrid Retrieval (clean-masked) ...")
    sync_laws_cache_from_drive()
    encoder = OfflineBGEM3(MODEL_PATH)
    law_dense, law_sparse = encode_or_load_laws(encoder, laws_df)
    backup_laws_cache_to_drive()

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

    del encoder, law_dense, law_sparse
    del val_de_d, val_de_s, val_en_d, val_en_s, test_de_d, test_de_s, test_en_d, test_en_s
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 1B: Clean-Corpus Dual BM25 (Char4 + Decomp) + LawCode Clf
    # ------------------------------------------------------------------
    print("\n[Stage 1B] Building Clean-Corpus Dual BM25 + German Decompounder + LawCode Clf ...")
    code_index = FixedLawCodeEntityIndex(citations)
    cit_index = CitationEntityIndex(citations, code_index.valid_codes)

    clean_bm25_texts = [bm25_law_texts[int(i)] for i in clean_idx]
    decompounder = GermanDecompounder(clean_bm25_texts, min_df=8)

    bm25_char4 = FastBM25(
        tokenizer=tokenize_word_and_char4, k1=BM25_K1, b=BM25_B, min_df=2, max_df_ratio=0.5
    ).fit(clean_bm25_texts)

    bm25_decomp = FastBM25(
        tokenizer=decompounder.tokenize_word_and_decomp,
        k1=BM25_K1,
        b=BM25_B,
        min_df=2,
        max_df_ratio=0.5,
    ).fit(clean_bm25_texts)

    val_c4_top, val_c4_full = score_clean_bm25(
        bm25_char4, clean_idx, len(laws_df), val_de, val_qids, top_n=BM25_TOP_N
    )
    test_c4_top, test_c4_full = score_clean_bm25(
        bm25_char4, clean_idx, len(laws_df), test_de, test_qids, top_n=BM25_TOP_N
    )
    val_dc_top, val_dc_full = score_clean_bm25(
        bm25_decomp, clean_idx, len(laws_df), val_de, val_qids, top_n=DECOMP_TOP_N
    )
    test_dc_top, test_dc_full = score_clean_bm25(
        bm25_decomp, clean_idx, len(laws_df), test_de, test_qids, top_n=DECOMP_TOP_N
    )

    # Train DualRidge Law-Code Classifier on train.csv
    train_queries = train_df["query"].astype(str).tolist()
    train_gold_codes = extract_gold_law_codes(train_df, law_citation_set)
    clf = DualRidgeLawCodeClassifier(
        tokenizer=decompounder.tokenize_word_and_decomp, min_code_count=3, lam=2.0
    ).fit(train_queries, train_gold_codes)
    val_clf_preds = dict(zip(val_qids, clf.predict(val_de, top_m=10)))
    test_clf_preds = dict(zip(test_qids, clf.predict(test_de, top_m=10)))

    val_v07_top = build_v07_boosted_top_ids(
        val_qids, val_de, val_c4_top, val_dc_top, doc_codes, code_index, clf.code_prior, val_clf_preds
    )
    test_v07_top = build_v07_boosted_top_ids(
        test_qids, test_de, test_c4_top, test_dc_top, doc_codes, code_index, clf.code_prior, test_clf_preds
    )

    # ------------------------------------------------------------------
    # Stage 1C: Build Expanded Clean Union Candidate Pools
    # ------------------------------------------------------------------
    print("\n[Stage 1C] Building Expanded Clean Union Pools ...")
    val_union = build_clean_union_candidates(
        val_qids, val_de, val_bge_scores, noise_mask,
        val_c4_top, val_c4_full, val_dc_top, val_dc_full, val_v07_top,
        citations, doc_codes, code_index, cit_index, clf.code_prior, val_clf_preds,
    )
    test_union = build_clean_union_candidates(
        test_qids, test_de, test_bge_scores, noise_mask,
        test_c4_top, test_c4_full, test_dc_top, test_dc_full, test_v07_top,
        citations, doc_codes, code_index, cit_index, clf.code_prior, test_clf_preds,
    )

    # Report val union recall ceiling before reranking
    val_noexp_mask = [is_no_explicit_query(q, cit_index, code_index.valid_codes) for q in val_de]
    all_rec, ne_rec = [], []
    for row, is_ne in zip(val_df.itertuples(index=False), val_noexp_mask):
        qid = str(row.query_id)
        gold_l = set(parse_citations(row.gold_citations)) & law_citation_set
        pool_l = {it["citation"] for it in val_union[qid]}
        r = len(pool_l & gold_l) / len(gold_l) if gold_l else 1.0
        all_rec.append(r)
        if is_ne:
            ne_rec.append(r)
    print(
        f"  >>> VAL Union Pool LawOnly Recall Ceiling: ALL={np.mean(all_rec):.4f} "
        f"(old V3=0.3062) | NoExp={np.mean(ne_rec):.4f}"
    )

    del bm25_char4, bm25_decomp, clean_bm25_texts, bm25_law_texts
    del val_bge_scores, test_bge_scores, val_c4_full, test_c4_full, val_dc_full, test_dc_full
    gc.collect()

    # ------------------------------------------------------------------
    # Stage 2: Unified Cross-Encoder Reranking (BAAI/bge-reranker-v2-m3)
    # ------------------------------------------------------------------
    print("\n[Stage 2] Unified Cross-Encoder Reranking (BAAI/bge-reranker-v2-m3) ...")
    reranker = CrossEncoderReranker(RERANKER_NAME)
    attach_reranker_scores(reranker, val_qids, val_de, val_union, bge_law_texts)
    attach_reranker_scores(reranker, test_qids, test_de, test_union, bge_law_texts)

    # ------------------------------------------------------------------
    # Stage 3: Save compressed candidate features (+ Drive backup)
    # ------------------------------------------------------------------
    payload = {
        "meta": {
            "version": "v3.5_clean_decomp_codeprior",
            "bge_top_n": BGE_TOP_N,
            "bm25_top_n": BM25_TOP_N,
            "decomp_top_n": DECOMP_TOP_N,
            "v07_top_n": V07_TOP_N,
            "noise_dropped": int(noise_mask.sum()),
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
    print(f"\n[Stage 3] Saved {CANDIDATES_OUT} ({size_mb:.2f} MB)")

    if DRIVE_ROOT.exists():
        DRIVE_OUT.mkdir(parents=True, exist_ok=True)
        shutil.copy2(CANDIDATES_OUT, DRIVE_OUT / CANDIDATES_OUT.name)
        print(f"  [Drive Backup] Copied to {DRIVE_OUT / CANDIDATES_OUT.name}")

    # ------------------------------------------------------------------
    # Stage 4: Evaluate on val.csv & Export submission_v35_clean_laws.csv
    # ------------------------------------------------------------------
    print("\n[Stage 4] Evaluating V3.5 Clean Fusion on val.csv ...")
    val_scored = score_v35_split(val_union)
    test_scored = score_v35_split(test_union)

    val_ranked_cits = {q: [it["citation"] for it in items] for q, items in val_scored.items()}
    evaluate_ranked_predictions(
        val_df, val_ranked_cits, top_k=10, law_citation_set=law_citation_set, name="V3.5 Clean Fixed K=10"
    )

    f1s, lf1s, ks = [], [], []
    for row in val_df.itertuples(index=False):
        qid = str(row.query_id)
        gold = set(parse_citations(row.gold_citations))
        sel = select_adaptive(val_scored[qid], ratio=0.75, min_k=3, max_k=15)
        ks.append(len(sel))
        f1s.append(prf1(set(sel), gold)[2])
        lf1s.append(prf1(set(sel) & law_citation_set, gold & law_citation_set)[2])
    print(
        f"\n>>> V3.5 Clean Adaptive(0.75) | avg_K={np.mean(ks):.1f} | "
        f"Overall Macro F1={np.mean(f1s):.4f} | LawOnly F1={np.mean(lf1s):.4f}"
    )

    rows = []
    for qid in test_qids:
        sel = select_adaptive(test_scored[qid], ratio=0.75, min_k=3, max_k=15)
        rows.append({"query_id": qid, "predicted_citations": ";".join(sel)})
    sub_df = pd.DataFrame(rows)
    sub_df.to_csv(SUBMISSION_OUT, index=False)
    print(f"Saved {SUBMISSION_OUT} ({len(sub_df)} rows)")
    if DRIVE_ROOT.exists():
        shutil.copy2(SUBMISSION_OUT, DRIVE_OUT / SUBMISSION_OUT.name)
        print(f"  [Drive Backup] Copied to {DRIVE_OUT / SUBMISSION_OUT.name}")

    print(f"\nAll done in {time.perf_counter() - t_total:.1f}s!")


if __name__ == "__main__":
    main()
