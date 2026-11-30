"""V3 Local Fusion & Evaluation Script (CPU-only, <1s).

Loads cached union candidate features (`fusion_v3_candidates.json.gz`) exported by
`run_fusion_v3_on_colab.py`, compares clean low-DOF fusion & truncation strategies
on `val.csv`, prints per-query diagnostics, and generates `submission_fusion_v3_laws.csv`.

Usage:
    python3 fuse_candidates_local.py
    python3 fuse_candidates_local.py --candidates fusion_v3_candidates.json.gz --strategy f1_linear --top-k 8
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eval_metrics import evaluate_ranked_predictions, parse_citations, prf1, sweep_top_k


def load_candidates(path: Path) -> dict[str, Any]:
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def _minmax(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def _positive_minmax(arr: np.ndarray) -> np.ndarray:
    """Min-max normalize strictly positive entries; keep <=0 entries at 0."""
    out = np.zeros_like(arr, dtype=np.float32)
    mask = arr > 0
    if not np.any(mask):
        return out
    vals = arr[mask]
    lo = float(vals.min())
    hi = float(vals.max())
    if hi - lo < 1e-8:
        out[mask] = 1.0
    else:
        out[mask] = (vals - lo) / (hi - lo)
    return out


def score_candidates_for_split(
    split_data: dict[str, list[dict[str, Any]]],
    strategy: str,
    rrf_k: int = 60,
) -> dict[str, list[dict[str, Any]]]:
    """Compute fused score per candidate and return candidates sorted descending."""
    ranked_out: dict[str, list[dict[str, Any]]] = {}

    for qid, items in split_data.items():
        if not items:
            ranked_out[qid] = []
            continue

        rr_logits = np.array([it["rerank_logit"] for it in items], dtype=np.float32)
        rr_probs = np.array([it["rerank_prob"] for it in items], dtype=np.float32)
        bge_scores = np.array([it["bge_score"] for it in items], dtype=np.float32)
        bm25_scores = np.array([it["bm25_score"] for it in items], dtype=np.float32)
        code_scores = np.array([it["code_score"] for it in items], dtype=np.float32)
        cit_scores = np.array([it["cit_score"] for it in items], dtype=np.float32)

        bge_ranks = np.array([it["bge_rank"] for it in items], dtype=np.int32)
        bm25_ranks = np.array([it["bm25_rank"] for it in items], dtype=np.int32)

        # Reranker rank within the union pool (1-based)
        rr_order = np.argsort(rr_logits)[::-1]
        rr_ranks = np.empty(len(items), dtype=np.int32)
        rr_ranks[rr_order] = np.arange(1, len(items) + 1, dtype=np.int32)

        rr_norm = _minmax(rr_logits)
        bge_norm = _minmax(bge_scores)
        bm25_norm = _positive_minmax(bm25_scores)

        if strategy == "v06_e1_only":
            # Reproduce V0.6 E1 (BM25 + LawCode + Citation)
            bm25_rrf = np.where(bm25_ranks > 0, 1.0 / (rrf_k + bm25_ranks), 0.0)
            fused = bm25_rrf + 0.012 * code_scores + 0.06 * cit_scores

        elif strategy == "v2_rerank_bge_pool":
            # Reproduce V2 (0.75 Rerank + 0.25 BGE) restricted to BGE top-150
            in_bge = np.array([it.get("in_bge", True) for it in items], dtype=bool)
            fused = np.where(in_bge, 0.75 * rr_norm + 0.25 * bge_norm, -1.0)

        elif strategy == "union_rerank_only":
            # Pure Cross-Encoder over the union pool (measures union recall gain)
            fused = rr_logits

        elif strategy == "f1_linear":
            # Clean low-DOF linear fusion with entity priors
            fused = (
                0.45 * rr_norm
                + 0.15 * bge_norm
                + 0.20 * bm25_norm
                + 0.15 * code_scores
                + 0.65 * cit_scores
            )

        elif strategy == "f2_rrf_entity":
            # Rank-based RRF across Rerank + BGE + BM25 + Entity boosts
            rr_rrf = 1.0 / (rrf_k + rr_ranks)
            bge_rrf = np.where(bge_ranks > 0, 1.0 / (rrf_k + bge_ranks), 0.0)
            bm25_rrf = np.where(bm25_ranks > 0, 1.0 / (rrf_k + bm25_ranks), 0.0)
            fused = 1.0 * rr_rrf + 0.5 * bge_rrf + 0.8 * bm25_rrf + 0.012 * code_scores + 0.06 * cit_scores

        elif strategy == "f3_prob_entity":
            # Calibrated probability + lexical/entity prior (better for thresholding)
            fused = (
                0.50 * rr_probs
                + 0.15 * bge_norm
                + 0.15 * bm25_norm
                + 0.15 * code_scores
                + 0.75 * cit_scores
            )

        elif strategy == "f4_anchor_linear":
            # Explicit high-confidence citations (cit_score >= 0.90) pinned above non-anchors
            base = (
                0.45 * rr_norm
                + 0.15 * bge_norm
                + 0.20 * bm25_norm
                + 0.15 * code_scores
                + 0.40 * cit_scores
            )
            fused = base + np.where(cit_scores >= 0.90, 2.0, 0.0)

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        order = np.argsort(fused)[::-1]
        scored = []
        for idx in order:
            rec = dict(items[int(idx)])
            rec["fused_score"] = float(fused[int(idx)])
            rec["rerank_rank"] = int(rr_ranks[int(idx)])
            scored.append(rec)
        ranked_out[qid] = scored

    return ranked_out


def to_citation_lists(scored_map: dict[str, list[dict[str, Any]]]) -> dict[str, list[str]]:
    return {qid: [it["citation"] for it in items] for qid, items in scored_map.items()}


def select_adaptive(
    items: list[dict[str, Any]],
    ratio: float = 0.65,
    min_k: int = 3,
    max_k: int = 15,
    anchor_cit_thresh: float = 0.90,
) -> list[str]:
    """Adaptive truncation: keep explicit citation anchors + items within ratio of top non-anchor score."""
    if not items:
        return []
    selected: list[str] = []
    seen: set[str] = set()

    # 1. Always keep strong explicit citation anchors
    for it in items:
        if it["cit_score"] >= anchor_cit_thresh and it["citation"] not in seen:
            selected.append(it["citation"])
            seen.add(it["citation"])

    # 2. Reference top score among non-anchor (or all if all are anchors)
    non_anchors = [it for it in items if it["cit_score"] < anchor_cit_thresh]
    ref_score = non_anchors[0]["fused_score"] if non_anchors else items[0]["fused_score"]
    thresh = ref_score * ratio

    for it in items:
        if len(selected) >= max_k:
            break
        cit = it["citation"]
        if cit in seen:
            continue
        if it["fused_score"] >= thresh:
            selected.append(cit)
            seen.add(cit)

    # 3. Enforce min_k floor
    if len(selected) < min_k:
        for it in items:
            if len(selected) >= min_k:
                break
            cit = it["citation"]
            if cit not in seen:
                selected.append(cit)
                seen.add(cit)

    return selected[:max_k]


def evaluate_adaptive_sweep(
    gold_df: pd.DataFrame,
    scored_map: dict[str, list[dict[str, Any]]],
    law_citation_set: set[str],
    ratios: tuple[float, ...] = (0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85),
    min_k: int = 3,
    max_k: int = 15,
) -> tuple[float, float, float]:
    best_ratio, best_f1, best_avg_k = ratios[0], -1.0, 0.0
    print(f"\n=== Adaptive Ratio Truncation Sweep (min_k={min_k}, max_k={max_k}) ===")
    for r in ratios:
        f1s, lf1s, ps, rs, ks = [], [], [], [], []
        for row in gold_df.itertuples(index=False):
            qid = str(row.query_id)
            gold = set(parse_citations(row.gold_citations))
            sel = select_adaptive(scored_map[qid], ratio=r, min_k=min_k, max_k=max_k)
            ks.append(len(sel))
            p, rec, f1 = prf1(set(sel), gold)
            _, _, lf1 = prf1(set(sel) & law_citation_set, gold & law_citation_set)
            ps.append(p)
            rs.append(rec)
            f1s.append(f1)
            lf1s.append(lf1)
        mf1 = float(np.mean(f1s))
        ak = float(np.mean(ks))
        print(
            f"  ratio={r:.2f} | avg_K={ak:4.1f} | Macro F1={mf1:.4f} "
            f"(P={np.mean(ps):.4f}, R={np.mean(rs):.4f}) | law_F1={np.mean(lf1s):.4f}"
        )
        if mf1 > best_f1:
            best_f1 = mf1
            best_ratio = r
            best_avg_k = ak
    return best_ratio, best_f1, best_avg_k


def print_per_query_diagnostics(
    gold_df: pd.DataFrame,
    scored_map: dict[str, list[dict[str, Any]]],
    law_citation_set: set[str],
    top_k: int,
    name: str,
) -> None:
    print(f"\n=== Per-Query Diagnostics on val.csv: {name} (K={top_k}) ===")
    for row in gold_df.itertuples(index=False):
        qid = str(row.query_id)
        gold = set(parse_citations(row.gold_citations))
        gold_law = gold & law_citation_set
        items = scored_map[qid]
        pred = [it["citation"] for it in items[:top_k]]
        p, r, f1 = prf1(set(pred), gold)
        tp_items = [it for it in items[:top_k] if it["citation"] in gold]
        union_hits = sum(1 for it in items if it["citation"] in gold_law)
        sources = []
        for it in tp_items:
            tags = []
            if it["cit_score"] > 0:
                tags.append("CIT")
            if it.get("in_bge"):
                tags.append(f"BGE#{it['bge_rank']}")
            if it.get("in_bm25"):
                tags.append(f"BM25#{it['bm25_rank']}")
            tags.append(f"RR#{it['rerank_rank']}")
            sources.append(f"{it['citation']}({'/'.join(tags)})")
        print(
            f"  {qid} | F1={f1:.4f} (P={p:.2f}, R={r:.2f}) | "
            f"TP={len(tp_items)}/{len(gold)} (gold_law={len(gold_law)}, in_union={union_hits})"
        )
        if sources:
            print(f"       hits: {', '.join(sources)}")


def run_evaluation_and_export(
    data: dict[str, Any],
    data_dir: Path,
    out_path: Path,
    chosen_strategy: str | None = None,
    chosen_k: int | None = None,
    use_adaptive: bool = False,
    adaptive_ratio: float = 0.70,
) -> None:
    val_df = pd.read_csv(data_dir / "val.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    laws_df = pd.read_csv(data_dir / "laws_de.csv", usecols=["citation"])
    law_citation_set = set(laws_df["citation"].astype(str).tolist())
    test_qids = test_df["query_id"].astype(str).tolist()

    val_data = data["val"]
    test_data = data["test"]

    # Check union recall ceiling first
    union_r_all, union_r_law, union_sizes = [], [], []
    for row in val_df.itertuples(index=False):
        qid = str(row.query_id)
        gold = set(parse_citations(row.gold_citations))
        gold_law = gold & law_citation_set
        pool = {it["citation"] for it in val_data[qid]}
        union_sizes.append(len(pool))
        union_r_all.append(len(pool & gold) / len(gold) if gold else 1.0)
        union_r_law.append(len(pool & gold_law) / len(gold_law) if gold_law else 1.0)
    print(
        f"\n>>> Union Pool Ceiling on val.csv | avg_size={np.mean(union_sizes):.1f} | "
        f"Overall Recall={np.mean(union_r_all):.4f} | LawOnly Recall={np.mean(union_r_law):.4f}"
    )

    strategies = [
        ("v06_e1_only", "Baseline: V0.6 E1 (BM25 + LawCode + Cit)"),
        ("v2_rerank_bge_pool", "Baseline: V2 (BGE Pool + Rerank 0.75/0.25)"),
        ("union_rerank_only", "Union + Reranker Only"),
        ("f1_linear", "F1. Linear Score Fusion + Entity Priors"),
        ("f2_rrf_entity", "F2. RRF (RR+BGE+BM25) + Entity Priors"),
        ("f3_prob_entity", "F3. Rerank Prob + Lexical + Entity Priors"),
        ("f4_anchor_linear", "F4. Citation-Anchor + Linear Fusion"),
    ]

    summary_rows = []
    scored_val_cache: dict[str, dict[str, list[dict[str, Any]]]] = {}
    best_fusion = None  # (f1, strategy_key, k)

    for key, label in strategies:
        scored_val = score_candidates_for_split(val_data, strategy=key)
        scored_val_cache[key] = scored_val
        ranked_val = to_citation_lists(scored_val)

        best_k, m = sweep_top_k(
            val_df,
            ranked_val,
            ks=(3, 4, 5, 6, 8, 10, 12, 15, 20),
            law_citation_set=law_citation_set,
            name=label,
        )
        summary_rows.append(
            {
                "strategy": key,
                "best_K": best_k,
                "val_F1": m["macro_f1"],
                "val_P": m["macro_precision"],
                "val_R": m["macro_recall"],
                "law_F1": m["law_f1"],
                "law_R@20": m["law_recall@20"],
                "law_R@100": m["law_recall@100"],
            }
        )
        if key.startswith("f"):
            if best_fusion is None or m["macro_f1"] > best_fusion[0]:
                best_fusion = (m["macro_f1"], key, best_k)

    print(f"\n{'=' * 95}")
    print("V3 FULL-PIPELINE FUSION SUMMARY (laws_de.csv | val.csv)")
    print(pd.DataFrame(summary_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    assert best_fusion is not None
    win_f1, win_key, win_k = best_fusion
    final_key = chosen_strategy or win_key
    final_k = chosen_k or win_k

    # Also test adaptive truncation on the winning fusion strategy
    ad_ratio, ad_f1, ad_avg_k = evaluate_adaptive_sweep(
        val_df, scored_val_cache[final_key], law_citation_set
    )

    print_per_query_diagnostics(
        val_df, scored_val_cache[final_key], law_citation_set, top_k=final_k, name=final_key
    )

    # Export test submission
    scored_test = score_candidates_for_split(test_data, strategy=final_key)
    preds = []
    if use_adaptive:
        use_r = adaptive_ratio if chosen_strategy else ad_ratio
        print(f"\n>>> Exporting TEST with {final_key} + Adaptive(ratio={use_r:.2f})")
        for qid in test_qids:
            sel = select_adaptive(scored_test[qid], ratio=use_r, min_k=3, max_k=15)
            preds.append(";".join(sel))
    else:
        print(
            f"\n>>> Exporting TEST with {final_key} | fixed top_k={final_k} "
            f"(val Macro F1={win_f1:.4f}; adaptive best={ad_f1:.4f} @ ratio={ad_ratio:.2f}, avg_K={ad_avg_k:.1f})"
        )
        for qid in test_qids:
            sel = [it["citation"] for it in scored_test[qid][:final_k]]
            preds.append(";".join(sel))

    sub = pd.DataFrame({"query_id": test_qids, "predicted_citations": preds})
    sub.to_csv(out_path, index=False)
    avg_len = float(np.mean([len(p.split(";")) if p else 0 for p in preds]))
    print(f"Saved {out_path} | shape={sub.shape} | avg predicted citations={avg_len:.1f}")
    print(sub.head(5).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Local CPU fusion & ablation over V3 union candidates.")
    parser.add_argument("--candidates", type=Path, default=Path("fusion_v3_candidates.json.gz"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("submission_fusion_v3_laws.csv"))
    parser.add_argument("--strategy", type=str, default=None, help="Override winning strategy (e.g. f1_linear, f2_rrf_entity, f4_anchor_linear)")
    parser.add_argument("--top-k", type=int, default=None, help="Override fixed top_k")
    parser.add_argument("--adaptive", action="store_true", help="Use adaptive ratio truncation instead of fixed top_k")
    parser.add_argument("--adaptive-ratio", type=float, default=0.70)
    args = parser.parse_args()

    data = load_candidates(args.candidates)
    run_evaluation_and_export(
        data=data,
        data_dir=args.data_dir,
        out_path=args.out,
        chosen_strategy=args.strategy,
        chosen_k=args.top_k,
        use_adaptive=args.adaptive,
        adaptive_ratio=args.adaptive_ratio,
    )


if __name__ == "__main__":
    main()
