"""V4 Local Joint Fusion: Laws (V3) + Court BGE Leading Cases (V4) (CPU-only, <1s).

Loads:
  - `fusion_v3_candidates.json.gz` (laws_de.csv V3 union + reranker features)
  - `court_bge_v4_candidates.json.gz` (court_bge_96k V4 union + reranker + statute-link features)

Evaluates:
  1. Court-only retrieval & reranking quality on val.csv (CourtOnly F1 / Recall)
  2. Joint Laws + Court fusion strategies on val.csv (Overall Macro F1)
Exports `submission_v4_laws_and_court.csv`.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eval_metrics import parse_citations, prf1
from fuse_candidates_local import (
    _minmax,
    _positive_minmax,
    load_candidates,
    score_candidates_for_split,
    select_adaptive,
)


def score_court_split(
    split_data: dict[str, list[dict[str, Any]]],
    strategy: str = "c1_linear",
) -> dict[str, list[dict[str, Any]]]:
    ranked_out: dict[str, list[dict[str, Any]]] = {}
    for qid, items in split_data.items():
        if not items:
            ranked_out[qid] = []
            continue
        rr_logits = np.array([it["rerank_logit"] for it in items], dtype=np.float32)
        rr_probs = np.array([it["rerank_prob"] for it in items], dtype=np.float32)
        bge_scores = np.array([it["bge_score"] for it in items], dtype=np.float32)
        bm25_scores = np.array([it["bm25_score"] for it in items], dtype=np.float32)
        stat_ov = np.array([it.get("statute_overlap", 0.0) for it in items], dtype=np.float32)

        rr_order = np.argsort(rr_logits)[::-1]
        rr_ranks = np.empty(len(items), dtype=np.int32)
        rr_ranks[rr_order] = np.arange(1, len(items) + 1, dtype=np.int32)

        rr_norm = _minmax(rr_logits)
        bge_norm = _minmax(bge_scores)
        bm25_norm = _positive_minmax(bm25_scores)
        stat_norm = _positive_minmax(stat_ov)

        if strategy == "c0_rerank_only":
            fused = rr_logits
        elif strategy == "c1_linear":
            fused = 0.55 * rr_norm + 0.20 * bge_norm + 0.15 * bm25_norm + 0.10 * stat_norm
        elif strategy == "c2_prob_stat":
            fused = 0.60 * rr_probs + 0.20 * bge_norm + 0.10 * bm25_norm + 0.10 * stat_norm
        elif strategy == "c3_bge_rr":
            fused = 0.70 * rr_norm + 0.30 * bge_norm
        else:
            raise ValueError(f"Unknown court strategy: {strategy}")

        order = np.argsort(fused)[::-1]
        scored = []
        for idx in order:
            rec = dict(items[int(idx)])
            rec["fused_score"] = float(fused[int(idx)])
            rec["rerank_rank"] = int(rr_ranks[int(idx)])
            scored.append(rec)
        ranked_out[qid] = scored
    return ranked_out


def select_court_by_prob(
    items: list[dict[str, Any]],
    prob_thresh: float = 0.20,
    min_k: int = 0,
    max_k: int = 10,
) -> list[str]:
    sel = [it["citation"] for it in items if it["rerank_prob"] >= prob_thresh][:max_k]
    if len(sel) < min_k:
        sel = [it["citation"] for it in items[:min_k]]
    return sel


def select_court_by_ratio(
    items: list[dict[str, Any]],
    ratio: float = 0.80,
    min_prob: float = 0.05,
    min_k: int = 0,
    max_k: int = 10,
) -> list[str]:
    if not items:
        return []
    top_s = items[0]["fused_score"]
    thresh = top_s * ratio
    sel = [
        it["citation"]
        for it in items
        if it["fused_score"] >= thresh and it["rerank_prob"] >= min_prob
    ][:max_k]
    if len(sel) < min_k:
        sel = [it["citation"] for it in items[:min_k]]
    return sel


def eval_joint_predictions(
    gold_df: pd.DataFrame,
    pred_map: dict[str, list[str]],
    law_citation_set: set[str],
) -> dict[str, float]:
    all_p, all_r, all_f1 = [], [], []
    law_f1, court_f1, ks = [], [], []
    for row in gold_df.itertuples(index=False):
        qid = str(row.query_id)
        gold = set(parse_citations(row.gold_citations))
        pred = set(pred_map.get(qid, []))
        ks.append(len(pred))
        p, r, f1 = prf1(pred, gold)
        all_p.append(p)
        all_r.append(r)
        all_f1.append(f1)

        gold_law = gold & law_citation_set
        pred_law = pred & law_citation_set
        _, _, lf1 = prf1(pred_law, gold_law)
        law_f1.append(lf1)

        gold_court = gold - law_citation_set
        pred_court = pred - law_citation_set
        _, _, cf1 = prf1(pred_court, gold_court)
        court_f1.append(cf1)

    return {
        "avg_k": float(np.mean(ks)),
        "macro_p": float(np.mean(all_p)),
        "macro_r": float(np.mean(all_r)),
        "macro_f1": float(np.mean(all_f1)),
        "law_f1": float(np.mean(law_f1)),
        "court_f1": float(np.mean(court_f1)),
    }


def run_joint_evaluation_and_export(
    law_data: dict[str, Any],
    court_data: dict[str, Any],
    data_dir: Path,
    out_path: Path,
    law_ratio: float = 0.75,
    court_strategy: str = "c1_linear",
    override_mode: str | None = None,
    override_param: float | None = None,
) -> None:
    val_df = pd.read_csv(data_dir / "val.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    laws_df = pd.read_csv(data_dir / "laws_de.csv", usecols=["citation"])
    law_citation_set = set(laws_df["citation"].astype(str).tolist())
    test_qids = test_df["query_id"].astype(str).tolist()

    # 1. Check Court Union Ceiling on val.csv
    court_union_r, bge_union_r, union_sizes = [], [], []
    for row in val_df.itertuples(index=False):
        qid = str(row.query_id)
        gold = set(parse_citations(row.gold_citations))
        gold_court = gold - law_citation_set
        gold_bge = {c for c in gold_court if c.startswith("BGE ")}
        pool = {it["citation"] for it in court_data["val"][qid]}
        union_sizes.append(len(pool))
        if gold_court:
            court_union_r.append(len(pool & gold_court) / len(gold_court))
        if gold_bge:
            bge_union_r.append(len(pool & gold_bge) / len(gold_bge))
    print(
        f"\n>>> Court BGE-96k Union Ceiling on val.csv | avg_size={np.mean(union_sizes):.1f} | "
        f"All-Court Recall={np.mean(court_union_r):.4f} | BGE-Only Recall={np.mean(bge_union_r):.4f}"
    )

    # 2. Score laws (V3 proven f1_linear + adaptive ratio=0.75)
    law_val_scored = score_candidates_for_split(law_data["val"], strategy="f1_linear")
    law_test_scored = score_candidates_for_split(law_data["test"], strategy="f1_linear")

    law_val_preds = {
        qid: select_adaptive(items, ratio=law_ratio, min_k=3, max_k=15)
        for qid, items in law_val_scored.items()
    }
    law_test_preds = {
        qid: select_adaptive(items, ratio=law_ratio, min_k=3, max_k=15)
        for qid, items in law_test_scored.items()
    }
    base_m = eval_joint_predictions(val_df, law_val_preds, law_citation_set)
    print(
        f"\n>>> Laws-Only V3 Baseline (f1_linear adaptive ratio={law_ratio}) | "
        f"avg_K={base_m['avg_k']:.1f} | Overall F1={base_m['macro_f1']:.4f} "
        f"(P={base_m['macro_p']:.4f}, R={base_m['macro_r']:.4f}) | LawF1={base_m['law_f1']:.4f}"
    )

    # 3. Compare Court scoring strategies at fixed K=5 & K=10 on CourtOnly F1
    print("\n=== Court-Only Strategy Comparison on val.csv ===")
    best_cs = court_strategy
    best_cs_f1 = -1.0
    court_val_cache: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for cs in ("c0_rerank_only", "c1_linear", "c2_prob_stat", "c3_bge_rr"):
        scored_c = score_court_split(court_data["val"], strategy=cs)
        court_val_cache[cs] = scored_c
        r20s, r50s, cf1_5, cf1_10 = [], [], [], []
        for row in val_df.itertuples(index=False):
            qid = str(row.query_id)
            gold_court = set(parse_citations(row.gold_citations)) - law_citation_set
            ranked = [it["citation"] for it in scored_c[qid]]
            r20s.append(len(set(ranked[:20]) & gold_court) / len(gold_court) if gold_court else 1.0)
            r50s.append(len(set(ranked[:50]) & gold_court) / len(gold_court) if gold_court else 1.0)
            cf1_5.append(prf1(set(ranked[:5]), gold_court)[2])
            cf1_10.append(prf1(set(ranked[:10]), gold_court)[2])
        m5, m10 = float(np.mean(cf1_5)), float(np.mean(cf1_10))
        print(
            f"  {cs:16s} | Court F1@5={m5:.4f} | Court F1@10={m10:.4f} | "
            f"Court R@20={np.mean(r20s):.4f} | R@50={np.mean(r50s):.4f}"
        )
        if max(m5, m10) > best_cs_f1:
            best_cs_f1 = max(m5, m10)
            best_cs = cs

    use_cs = court_strategy if override_mode else best_cs
    court_val_scored = court_val_cache[use_cs]
    court_test_scored = score_court_split(court_data["test"], strategy=use_cs)
    print(f"\n>>> Using Court Strategy: {use_cs}")

    # 4. Sweep Joint Laws + Court Budgets (Fixed Court K, Prob Threshold, Adaptive Ratio)
    candidates_cfg: list[tuple[str, float, dict[str, float]]] = []

    print("\n=== Joint Laws (V3 Adaptive) + Court Fixed-K Sweep ===")
    for ck in (2, 3, 4, 5, 6, 8, 10, 12):
        joint_val = {
            qid: law_val_preds[qid] + [it["citation"] for it in court_val_scored[qid][:ck]]
            for qid in law_val_preds
        }
        m = eval_joint_predictions(val_df, joint_val, law_citation_set)
        print(
            f"  court_K={ck:2d} | avg_K={m['avg_k']:4.1f} | Overall F1={m['macro_f1']:.4f} "
            f"(P={m['macro_p']:.4f}, R={m['macro_r']:.4f}) | LawF1={m['law_f1']:.4f} | CourtF1={m['court_f1']:.4f}"
        )
        candidates_cfg.append(("fixed_k", float(ck), m))

    print("\n=== Joint Laws (V3 Adaptive) + Court Rerank-Prob Threshold Sweep ===")
    for pt in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
        joint_val = {
            qid: law_val_preds[qid] + select_court_by_prob(court_val_scored[qid], prob_thresh=pt, min_k=0, max_k=12)
            for qid in law_val_preds
        }
        m = eval_joint_predictions(val_df, joint_val, law_citation_set)
        print(
            f"  prob>={pt:.2f} | avg_K={m['avg_k']:4.1f} | Overall F1={m['macro_f1']:.4f} "
            f"(P={m['macro_p']:.4f}, R={m['macro_r']:.4f}) | LawF1={m['law_f1']:.4f} | CourtF1={m['court_f1']:.4f}"
        )
        candidates_cfg.append(("prob", pt, m))

    print("\n=== Joint Laws (V3 Adaptive) + Court Adaptive-Ratio Sweep ===")
    for rt in (0.70, 0.75, 0.80, 0.85, 0.90):
        joint_val = {
            qid: law_val_preds[qid] + select_court_by_ratio(court_val_scored[qid], ratio=rt, min_prob=0.05, min_k=0, max_k=12)
            for qid in law_val_preds
        }
        m = eval_joint_predictions(val_df, joint_val, law_citation_set)
        print(
            f"  ratio={rt:.2f} | avg_K={m['avg_k']:4.1f} | Overall F1={m['macro_f1']:.4f} "
            f"(P={m['macro_p']:.4f}, R={m['macro_r']:.4f}) | LawF1={m['law_f1']:.4f} | CourtF1={m['court_f1']:.4f}"
        )
        candidates_cfg.append(("ratio", rt, m))

    win_mode, win_param, win_m = max(candidates_cfg, key=lambda x: x[2]["macro_f1"])
    final_mode = override_mode or win_mode
    final_param = override_param if override_param is not None else win_param

    print(
        f"\n>>> Winner on val.csv: mode={win_mode} param={win_param} | "
        f"Overall Macro F1={win_m['macro_f1']:.4f} (vs Laws-Only {base_m['macro_f1']:.4f}, "
        f"delta={win_m['macro_f1'] - base_m['macro_f1']:+.4f})"
    )

    # Per-query court hit diagnostics on val.csv for winner
    print(f"\n=== Per-Query Court Diagnostics on val.csv ({final_mode}={final_param}) ===")
    for row in val_df.itertuples(index=False):
        qid = str(row.query_id)
        gold_court = set(parse_citations(row.gold_citations)) - law_citation_set
        items = court_val_scored[qid]
        if final_mode == "fixed_k":
            sel_c = [it["citation"] for it in items[: int(final_param)]]
        elif final_mode == "prob":
            sel_c = select_court_by_prob(items, prob_thresh=float(final_param), min_k=0, max_k=12)
        else:
            sel_c = select_court_by_ratio(items, ratio=float(final_param), min_prob=0.05, min_k=0, max_k=12)
        hits = [c for c in sel_c if c in gold_court]
        in_union = sum(1 for it in items if it["citation"] in gold_court)
        print(
            f"  {qid} | pred_court={len(sel_c):2d} | TP={len(hits)}/{len(gold_court)} (in_union={in_union}) "
            f"| hits={hits[:4]}"
        )

    # Export TEST submission
    preds = []
    court_counts = []
    for qid in test_qids:
        l_sel = law_test_preds[qid]
        items = court_test_scored[qid]
        if final_mode == "fixed_k":
            c_sel = [it["citation"] for it in items[: int(final_param)]]
        elif final_mode == "prob":
            c_sel = select_court_by_prob(items, prob_thresh=float(final_param), min_k=0, max_k=12)
        else:
            c_sel = select_court_by_ratio(items, ratio=float(final_param), min_prob=0.05, min_k=0, max_k=12)
        court_counts.append(len(c_sel))
        # Deduplicate preserving order
        combined = list(dict.fromkeys(l_sel + c_sel))
        preds.append(";".join(combined))

    sub = pd.DataFrame({"query_id": test_qids, "predicted_citations": preds})
    sub.to_csv(out_path, index=False)
    avg_total = float(np.mean([len(p.split(";")) if p else 0 for p in preds]))
    print(
        f"\nSaved {out_path} | shape={sub.shape} | "
        f"avg_total={avg_total:.1f} (avg_court={np.mean(court_counts):.1f})"
    )
    print(sub.head(5).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Joint Laws (V3) + Court BGE-96k (V4) local fusion.")
    parser.add_argument("--law-candidates", type=Path, default=Path("fusion_v3_candidates.json.gz"))
    parser.add_argument("--court-candidates", type=Path, default=Path("court_bge_v4_candidates.json.gz"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("submission_v4_laws_and_court.csv"))
    parser.add_argument("--law-ratio", type=float, default=0.75)
    parser.add_argument("--court-strategy", type=str, default="c1_linear")
    parser.add_argument("--mode", type=str, default=None, choices=["fixed_k", "prob", "ratio"])
    parser.add_argument("--param", type=float, default=None)
    args = parser.parse_args()

    law_data = load_candidates(args.law_candidates)
    court_data = load_candidates(args.court_candidates)
    run_joint_evaluation_and_export(
        law_data=law_data,
        court_data=court_data,
        data_dir=args.data_dir,
        out_path=args.out,
        law_ratio=args.law_ratio,
        court_strategy=args.court_strategy,
        override_mode=args.mode,
        override_param=args.param,
    )


if __name__ == "__main__":
    main()
