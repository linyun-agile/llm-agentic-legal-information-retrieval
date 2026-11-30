"""Fast Incremental V3.5 Clean-Corpus Reranking on Colab T4 (~90 seconds total!).

Reuses existing `fusion_v3_candidates.json.gz` (already has BGE-M3 Top-150 & reranker scores)
and adds clean-corpus Dual BM25 (Char4 + German Decompounding) + V0.7 CodePrior/Clf Top-100,
filtering out all 53,130 noise articles (N1 + PureNumericSR + N2 + N3).

Runs `BAAI/bge-reranker-v2-m3` in native `torch.float16` (5x faster than emulated bf16 on T4!)
strictly on newly-recalled candidates, and exports `fusion_v35_clean_candidates.json.gz`.
"""

from __future__ import annotations

import gc
import gzip
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

if Path("/content/data/laws_de.csv").exists():
    os.chdir("/content")
    if "/content" not in sys.path:
        sys.path.insert(0, "/content")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from baseline_bge_m3_laws import DATA_DIR, build_law_texts as build_bge_law_texts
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
from fuse_candidates_local import load_candidates, select_adaptive
from run_fusion_v35_clean_on_colab import (
    BM25_TOP_N,
    CANDIDATES_OUT,
    DECOMP_TOP_N,
    RERANKER_NAME,
    SUBMISSION_OUT,
    build_v07_boosted_top_ids,
    score_clean_bm25,
    score_v35_split,
)

V3_CANDS_PATH = Path("fusion_v3_candidates.json.gz")


class FastFP16Reranker:
    """Native FP16 Cross-Encoder Reranker (optimal for Tesla T4 Tensor Cores)."""

    def __init__(self, model_name: str = RERANKER_NAME):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            cap = torch.cuda.get_device_capability(0)
            # Use bf16 only on Ampere+ (sm_80+, e.g. L4/A100); use native fp16 on Turing (T4 sm_75)!
            self.dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
        else:
            self.dtype = torch.float32
        print(f"Loading Reranker {model_name} on {self.device} ({self.dtype}) ...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, torch_dtype=self.dtype
        )
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def score_pairs(self, pairs: list[tuple[str, str]], batch_size: int = 32) -> np.ndarray:
        if not pairs:
            return np.empty(0, dtype=np.float32)
        scores = np.empty(len(pairs), dtype=np.float32)
        t0 = time.perf_counter()
        # Sort by total char length for minimal padding waste
        order = np.argsort([len(q) + len(d) for q, d in pairs])
        for start in range(0, len(pairs), batch_size):
            end = min(start + batch_size, len(pairs))
            idx_batch = order[start:end]
            enc = self.tokenizer(
                [pairs[i][0] for i in idx_batch],
                [pairs[i][1] for i in idx_batch],
                padding=True,
                truncation=True,
                max_length=1024,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            logits = self.model(**enc).logits.squeeze(-1).float().cpu().numpy()
            scores[idx_batch] = logits
            if (start // batch_size) % 40 == 0 and start > 0:
                print(f"    Reranked {end:,}/{len(pairs):,} pairs ({time.perf_counter()-t0:.1f}s)...", flush=True)
        elapsed = time.perf_counter() - t0
        print(f"  Reranked {len(pairs):,} new pairs in {elapsed:.1f}s ({len(pairs)/max(elapsed,1e-6):.1f} pairs/s)", flush=True)
        return scores


def main() -> None:
    t_total = time.perf_counter()
    print(f"CWD={Path.cwd()} | DATA_DIR={DATA_DIR}", flush=True)

    v3_cands = load_candidates(V3_CANDS_PATH)
    laws_df = pd.read_csv(DATA_DIR / "laws_de.csv")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    qde_df = pd.read_csv(Path("queries_de.csv"))
    qde_map = dict(zip(qde_df["query_id"].astype(str), qde_df["query_de"].astype(str)))

    val_qids = val_df["query_id"].astype(str).tolist()
    test_qids = test_df["query_id"].astype(str).tolist()
    val_de = [qde_map[q] for q in val_qids]
    test_de = [qde_map[q] for q in test_qids]

    citations = laws_df["citation"].astype(str).tolist()
    doc_codes = [c.strip().split()[-1] if c.strip() else "" for c in citations]
    law_citation_set = set(citations)
    bge_law_texts = build_bge_law_texts(laws_df)
    bm25_law_texts = build_bm25_law_texts(laws_df)

    # Stage 0: Noise Mask
    print("\n[Stage 0] Computing Noise Mask (N1 + PureNumericSR + N2 + N3) ...", flush=True)
    flags = classify_noise_flags(laws_df)
    noise_mask = flags["n1_giant"] | flags["n1_numsr"] | flags["n2_empty"] | flags["n3_boiler"]
    clean_idx = np.where(~noise_mask)[0]
    print(f"  Total={len(laws_df):,} | Noise={int(noise_mask.sum()):,} | Clean={len(clean_idx):,}", flush=True)

    # Stage 1: Clean-Corpus Dual BM25 + LawCode Clf
    print("\n[Stage 1] Building Clean-Corpus Dual BM25 (Char4 + Decomp) + LawCode Clf ...", flush=True)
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

    val_c4_top, val_c4_full = score_clean_bm25(bm25_char4, clean_idx, len(laws_df), val_de, val_qids, top_n=BM25_TOP_N)
    test_c4_top, test_c4_full = score_clean_bm25(bm25_char4, clean_idx, len(laws_df), test_de, test_qids, top_n=BM25_TOP_N)
    val_dc_top, val_dc_full = score_clean_bm25(bm25_decomp, clean_idx, len(laws_df), val_de, val_qids, top_n=DECOMP_TOP_N)
    test_dc_top, test_dc_full = score_clean_bm25(bm25_decomp, clean_idx, len(laws_df), test_de, test_qids, top_n=DECOMP_TOP_N)

    clf = DualRidgeLawCodeClassifier(
        tokenizer=decompounder.tokenize_word_and_decomp, min_code_count=3, lam=2.0
    ).fit(train_df["query"].astype(str).tolist(), extract_gold_law_codes(train_df, law_citation_set))
    val_clf_preds = dict(zip(val_qids, clf.predict(val_de, top_m=10)))
    test_clf_preds = dict(zip(test_qids, clf.predict(test_de, top_m=10)))

    val_v07_top = build_v07_boosted_top_ids(
        val_qids, val_de, val_c4_top, val_dc_top, doc_codes, code_index, clf.code_prior, val_clf_preds
    )
    test_v07_top = build_v07_boosted_top_ids(
        test_qids, test_de, test_c4_top, test_dc_top, doc_codes, code_index, clf.code_prior, test_clf_preds
    )

    def merge_clean_pool(
        split_name: str,
        qids: list[str],
        q_des: list[str],
        c4_top: dict[str, list[int]],
        c4_full: dict[str, np.ndarray],
        dc_top: dict[str, list[int]],
        dc_full: dict[str, np.ndarray],
        v07_top: dict[str, list[int]],
        clf_preds: dict[str, dict[str, float]],
    ) -> tuple[dict[str, list[dict[str, Any]]], list[tuple[str, int, str, str]]]:
        union_map: dict[str, list[dict[str, Any]]] = {}
        new_pairs: list[tuple[str, int, str, str]] = []  # (qid, rec_idx, q_de, law_text)
        sizes = []

        for qid, q_de in zip(qids, q_des):
            q_codes = code_index.extract_codes(q_de)
            has_exp_code = any(v >= 0.99 for v in q_codes.values())
            cit_hits, _ = cit_index.extract_and_score(q_de)
            clf_map = clf_preds.get(qid, {})

            # Existing V3 candidates (minus noise, unless explicitly cited)
            v3_by_doc: dict[int, dict[str, Any]] = {}
            min_bge = 0.0
            bge_vals = [it["bge_score"] for it in v3_cands[split_name][qid] if it["bge_score"] > 0]
            if bge_vals:
                min_bge = float(min(bge_vals))
            for it in v3_cands[split_name][qid]:
                d = int(it["doc_id"])
                if noise_mask[d] and cit_hits.get(d, 0.0) < 0.5:
                    continue
                v3_by_doc[d] = it

            c4_list = c4_top[qid]
            c4_rmap = {int(d): r for r, d in enumerate(c4_list, start=1)}
            c4_row = c4_full[qid]

            dc_list = dc_top[qid]
            dc_rmap = {int(d): r for r, d in enumerate(dc_list, start=1)}
            dc_row = dc_full[qid]

            pool_ids: list[int] = []
            seen: set[int] = set()
            for d in list(v3_by_doc.keys()) + c4_list + dc_list + v07_top[qid] + list(cit_hits.keys()):
                di = int(d)
                if di not in seen:
                    seen.add(di)
                    pool_ids.append(di)

            sizes.append(len(pool_ids))
            recs: list[dict[str, Any]] = []
            for d in pool_ids:
                c = doc_codes[d]
                old = v3_by_doc.get(d)
                rec = {
                    "doc_id": d,
                    "citation": citations[d],
                    "in_bge": bool(old["in_bge"]) if old else False,
                    "in_bm25": d in c4_rmap,
                    "in_decomp": d in dc_rmap,
                    "bge_rank": int(old["bge_rank"]) if old else 0,
                    "bge_score": float(old["bge_score"]) if old else round(min_bge, 6),
                    "bm25_rank": c4_rmap.get(d, 0),
                    "bm25_score": round(float(c4_row[d]), 6),
                    "decomp_rank": dc_rmap.get(d, 0),
                    "decomp_score": round(float(dc_row[d]), 6),
                    "code_score": round(float(q_codes.get(c, 0.0)), 4),
                    "cit_score": round(float(cit_hits.get(d, 0.0)), 4),
                    "code_prior": round(float(clf.code_prior.get(c, 0.0)), 4),
                    "clf_score": round(float(clf_map.get(c, 0.0)), 4),
                    "has_explicit_code": has_exp_code,
                }
                if old is not None:
                    rec["rerank_logit"] = float(old["rerank_logit"])
                    rec["rerank_prob"] = float(old["rerank_prob"])
                else:
                    new_pairs.append((qid, len(recs), q_de, bge_law_texts[d]))
                recs.append(rec)
            union_map[qid] = recs

        print(
            f"  [{split_name}] Expanded clean pool avg_size={np.mean(sizes):.1f} | "
            f"new pairs to rerank={len(new_pairs):,}",
            flush=True,
        )
        return union_map, new_pairs

    print("\n[Stage 1C] Merging Clean V3 + Clean Char4 + Clean Decomp + V0.7 CodePrior/Clf ...", flush=True)
    val_union, val_new_pairs = merge_clean_pool(
        "val", val_qids, val_de, val_c4_top, val_c4_full, val_dc_top, val_dc_full, val_v07_top, val_clf_preds
    )
    test_union, test_new_pairs = merge_clean_pool(
        "test", test_qids, test_de, test_c4_top, test_c4_full, test_dc_top, test_dc_full, test_v07_top, test_clf_preds
    )

    # Print val union ceiling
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
        f"  >>> VAL Clean Union Pool LawOnly Recall Ceiling: ALL={np.mean(all_rec):.4f} "
        f"(old V3=0.3062) | NoExp={np.mean(ne_rec):.4f}",
        flush=True,
    )

    del bm25_char4, bm25_decomp, clean_bm25_texts, bm25_law_texts
    del val_c4_full, test_c4_full, val_dc_full, test_dc_full
    gc.collect()

    # Stage 2: Native FP16 Cross-Encoder Reranking ONLY on new pairs
    print("\n[Stage 2] Native FP16 Reranking (BAAI/bge-reranker-v2-m3) on new candidates ...", flush=True)
    reranker = FastFP16Reranker(RERANKER_NAME)

    for split_union, new_pairs in [(val_union, val_new_pairs), (test_union, test_new_pairs)]:
        if not new_pairs:
            continue
        logits = reranker.score_pairs([(q, d) for _, _, q, d in new_pairs], batch_size=32)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        for (qid, rec_idx, _, _), lg, pr in zip(new_pairs, logits, probs):
            split_union[qid][rec_idx]["rerank_logit"] = round(float(lg), 6)
            split_union[qid][rec_idx]["rerank_prob"] = round(float(pr), 6)

    # Stage 3: Save
    payload = {
        "meta": {
            "version": "v3.5_clean_decomp_codeprior_fast",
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
    print(f"\n[Stage 3] Saved {CANDIDATES_OUT} ({CANDIDATES_OUT.stat().st_size / (1024*1024):.2f} MB)", flush=True)

    # Stage 4: Evaluate & Export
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
        f"Overall Macro F1={np.mean(f1s):.4f} | LawOnly F1={np.mean(lf1s):.4f}",
        flush=True,
    )

    rows = []
    for qid in test_qids:
        sel = select_adaptive(test_scored[qid], ratio=0.75, min_k=3, max_k=15)
        rows.append({"query_id": qid, "predicted_citations": ";".join(sel)})
    pd.DataFrame(rows).to_csv(SUBMISSION_OUT, index=False)
    print(f"Saved {SUBMISSION_OUT} ({len(rows)} rows)", flush=True)
    print(f"\nAll done in {time.perf_counter() - t_total:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
