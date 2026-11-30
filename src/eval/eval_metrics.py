"""Evaluation utilities for LLM Agentic Legal Information Retrieval.

Computes competition-aligned Citation Macro-F1, Precision, Recall,
Recall@K, and separate breakdowns for statute (laws_de) vs court citations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def parse_citations(cell: str | float | None) -> list[str]:
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return []
    seen = set()
    out = []
    for item in str(cell).split(";"):
        c = item.strip()
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def prf1(pred: set[str], gold: set[str]) -> tuple[float, float, float]:
    if not pred and not gold:
        return 1.0, 1.0, 1.0
    if not pred or not gold:
        return 0.0, 0.0, 0.0
    tp = len(pred & gold)
    p = tp / len(pred)
    r = tp / len(gold)
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1


def evaluate_ranked_predictions(
    gold_df: pd.DataFrame,
    ranked_preds: dict[str, list[str]],
    top_k: int = 15,
    law_citation_set: set[str] | None = None,
    name: str = "Model",
    verbose: bool = True,
) -> dict[str, float]:
    """Evaluate ranked citation lists truncated at top_k against gold_df."""
    all_p, all_r, all_f1 = [], [], []
    law_p, law_r, law_f1 = [], [], []
    recalls = {k: [] for k in (10, 20, 50, 100)}
    law_recalls = {k: [] for k in (10, 20, 50, 100)}

    for row in gold_df.itertuples(index=False):
        qid = str(row.query_id)
        gold = set(parse_citations(row.gold_citations))
        ranked = ranked_preds.get(qid, [])
        pred_k = set(ranked[:top_k])

        p, r, f1 = prf1(pred_k, gold)
        all_p.append(p)
        all_r.append(r)
        all_f1.append(f1)

        for k in recalls:
            recalls[k].append(len(set(ranked[:k]) & gold) / len(gold) if gold else 1.0)

        if law_citation_set is not None:
            gold_law = gold & law_citation_set
            pred_law = pred_k & law_citation_set
            lp, lr, lf1 = prf1(pred_law, gold_law)
            law_p.append(lp)
            law_r.append(lr)
            law_f1.append(lf1)
            for k in law_recalls:
                law_recalls[k].append(
                    len(set(ranked[:k]) & gold_law) / len(gold_law) if gold_law else 1.0
                )

    metrics = {
        "top_k": top_k,
        "macro_precision": float(np.mean(all_p)),
        "macro_recall": float(np.mean(all_r)),
        "macro_f1": float(np.mean(all_f1)),
        **{f"recall@{k}": float(np.mean(v)) for k, v in recalls.items()},
    }
    if law_citation_set is not None:
        metrics.update(
            {
                "law_precision": float(np.mean(law_p)),
                "law_recall": float(np.mean(law_r)),
                "law_f1": float(np.mean(law_f1)),
                **{f"law_recall@{k}": float(np.mean(v)) for k, v in law_recalls.items()},
            }
        )

    if verbose:
        print(f"\n--- {name} (top_k={top_k}) ---")
        print(
            f"  Overall | Macro F1: {metrics['macro_f1']:.4f} "
            f"(P={metrics['macro_precision']:.4f}, R={metrics['macro_recall']:.4f})"
        )
        print(
            f"  Overall | R@10={metrics['recall@10']:.4f} | R@20={metrics['recall@20']:.4f} "
            f"| R@50={metrics['recall@50']:.4f} | R@100={metrics['recall@100']:.4f}"
        )
        if law_citation_set is not None:
            print(
                f"  LawOnly | Macro F1: {metrics['law_f1']:.4f} "
                f"(P={metrics['law_precision']:.4f}, R={metrics['law_recall']:.4f})"
            )
            print(
                f"  LawOnly | R@10={metrics['law_recall@10']:.4f} | R@20={metrics['law_recall@20']:.4f} "
                f"| R@50={metrics['law_recall@50']:.4f} | R@100={metrics['law_recall@100']:.4f}"
            )
    return metrics


def sweep_top_k(
    gold_df: pd.DataFrame,
    ranked_preds: dict[str, list[str]],
    ks: tuple[int, ...] = (5, 10, 15, 20, 25, 30, 40),
    law_citation_set: set[str] | None = None,
    name: str = "Model",
) -> tuple[int, dict[str, float]]:
    """Find best top_k by overall Macro-F1 on gold_df."""
    best_k = ks[0]
    best_metrics = None
    print(f"\n=== Top-K Sweep: {name} ===")
    for k in ks:
        m = evaluate_ranked_predictions(
            gold_df,
            ranked_preds,
            top_k=k,
            law_citation_set=law_citation_set,
            name=name,
            verbose=False,
        )
        law_str = f" | law_F1={m['law_f1']:.4f}" if law_citation_set is not None else ""
        print(
            f"  K={k:2d} | Macro F1={m['macro_f1']:.4f} "
            f"(P={m['macro_precision']:.4f}, R={m['macro_recall']:.4f}){law_str}"
        )
        if best_metrics is None or m["macro_f1"] > best_metrics["macro_f1"]:
            best_k = k
            best_metrics = m
    return best_k, best_metrics
