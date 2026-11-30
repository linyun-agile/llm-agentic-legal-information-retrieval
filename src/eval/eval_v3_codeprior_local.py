"""Fast local verification: Gated Core-Code Prior + OOF Law-Code Classifier on V3 Reranked Union Pool.

Uses cached `fusion_v3_candidates.json.gz` (already scored by BGE-M3 + BM25 + bge-reranker-v2-m3).
Tests adding:
  1. ue/oe bugfix in STATUTE_NAME_TO_CODE (catches e.g. val_008 'ungetreue Amtsführung' -> StGB)
  2. Core-Code Prior (log-frequency from train.csv)
  3. Learned Law-Code Classifier (DualRidgeLawCodeClassifier trained on train.csv)
  4. Explicit-Code Gating (apply Prior/Clf only or mainly when query has no explicit law code)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from baseline_bm25_laws import DATA_DIR, build_law_texts
from eval_metrics import evaluate_ranked_predictions, parse_citations, prf1
from exp_v07_decompound_codeprior_laws import (
    DualRidgeLawCodeClassifier,
    FixedLawCodeEntityIndex,
    GermanDecompounder,
    extract_gold_law_codes,
    is_no_explicit_query,
)
from baseline_bm25_de_entity_laws import CitationEntityIndex
from fuse_candidates_local import (
    _minmax,
    _positive_minmax,
    load_candidates,
    select_adaptive,
    to_citation_lists,
)

CANDS_PATH = Path("fusion_v3_candidates.json.gz")
QUERIES_DE_PATH = Path("queries_de.csv")


def score_v3_with_code_signals(
    split_data: dict[str, list[dict[str, Any]]],
    qtexts_map: dict[str, str],
    fixed_code_index: FixedLawCodeEntityIndex,
    code_prior: dict[str, float],
    clf_preds_map: dict[str, dict[str, float]],
    use_fixed_code: bool = False,
    w_prior: float = 0.0,
    w_clf: float = 0.0,
    gate_mode: str = "none",  # "none" | "hard" | "soft"
) -> dict[str, list[dict[str, Any]]]:
    ranked_out: dict[str, list[dict[str, Any]]] = {}

    for qid, items in split_data.items():
        if not items:
            ranked_out[qid] = []
            continue

        rr_logits = np.array([it["rerank_logit"] for it in items], dtype=np.float32)
        bge_scores = np.array([it["bge_score"] for it in items], dtype=np.float32)
        bm25_scores = np.array([it["bm25_score"] for it in items], dtype=np.float32)
        cit_scores = np.array([it["cit_score"] for it in items], dtype=np.float32)

        if use_fixed_code:
            q_codes = fixed_code_index.extract_codes(qtexts_map[qid])
            code_scores = np.array(
                [q_codes.get(it["citation"].strip().split()[-1], 0.0) for it in items],
                dtype=np.float32,
            )
        else:
            code_scores = np.array([it["code_score"] for it in items], dtype=np.float32)

        has_explicit_code = bool(np.any(code_scores >= 0.99))
        if gate_mode == "hard":
            gate = 0.0 if has_explicit_code else 1.0
        elif gate_mode == "soft":
            gate = 0.25 if has_explicit_code else 1.0
        else:
            gate = 1.0

        rr_norm = _minmax(rr_logits)
        bge_norm = _minmax(bge_scores)
        bm25_norm = _positive_minmax(bm25_scores)

        # Core-code prior & classifier score per candidate
        item_codes = [it["citation"].strip().split()[-1] for it in items]
        prior_arr = np.array([code_prior.get(c, 0.0) for c in item_codes], dtype=np.float32)
        clf_dict = clf_preds_map.get(qid, {})
        clf_arr = np.array([clf_dict.get(c, 0.0) for c in item_codes], dtype=np.float32)

        # V3 F1 linear base + gated code prior & classifier
        fused = (
            0.45 * rr_norm
            + 0.15 * bge_norm
            + 0.20 * bm25_norm
            + 0.15 * code_scores
            + 0.65 * cit_scores
            + gate * (w_prior * prior_arr + w_clf * clf_arr)
        )

        order = np.argsort(fused)[::-1]
        scored = []
        for idx in order:
            rec = dict(items[int(idx)])
            rec["fused_score"] = float(fused[int(idx)])
            scored.append(rec)
        ranked_out[qid] = scored

    return ranked_out


def eval_adaptive(
    gold_df: pd.DataFrame,
    scored_map: dict[str, list[dict[str, Any]]],
    law_citation_set: set[str],
    ratio: float = 0.75,
    min_k: int = 3,
    max_k: int = 15,
) -> dict[str, float]:
    f1s, lf1s, ks = [], [], []
    per_q = {}
    for row in gold_df.itertuples(index=False):
        qid = str(row.query_id)
        gold = set(parse_citations(row.gold_citations))
        sel = select_adaptive(scored_map[qid], ratio=ratio, min_k=min_k, max_k=max_k)
        ks.append(len(sel))
        _, _, f1 = prf1(set(sel), gold)
        _, _, lf1 = prf1(set(sel) & law_citation_set, gold & law_citation_set)
        f1s.append(f1)
        lf1s.append(lf1)
        per_q[qid] = (f1, lf1, len(sel), len(set(sel) & gold), len(gold & law_citation_set))
    return {
        "f1": float(np.mean(f1s)),
        "law_f1": float(np.mean(lf1s)),
        "avg_k": float(np.mean(ks)),
        "per_q": per_q,
    }


def main() -> None:
    print("Loading V3 candidates & datasets...")
    cands = load_candidates(CANDS_PATH)
    val_cands = cands["val"]

    laws_df = pd.read_csv(DATA_DIR / "laws_de.csv")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    q_de_df = pd.read_csv(QUERIES_DE_PATH)
    de_map = dict(zip(q_de_df["query_id"].astype(str), q_de_df["query_de"].astype(str)))

    citations = laws_df["citation"].astype(str).tolist()
    law_citation_set = set(citations)
    law_texts = build_law_texts(laws_df)

    fixed_code_index = FixedLawCodeEntityIndex(citations)
    cit_index = CitationEntityIndex(citations, fixed_code_index.valid_codes)

    val_qids = val_df["query_id"].astype(str).tolist()
    val_queries_de = [de_map[qid] for qid in val_qids]
    val_noexp_mask = [
        is_no_explicit_query(q, cit_index, fixed_code_index.valid_codes) for q in val_queries_de
    ]
    val_noexp_df = val_df[val_noexp_mask].reset_index(drop=True)

    # Train DualRidgeLawCodeClassifier on train.csv
    decompounder = GermanDecompounder(law_texts, min_df=8)
    train_queries = train_df["query"].astype(str).tolist()
    train_gold_codes = extract_gold_law_codes(train_df, law_citation_set)
    clf = DualRidgeLawCodeClassifier(
        tokenizer=decompounder.tokenize_word_and_decomp, min_code_count=3, lam=2.0
    ).fit(train_queries, train_gold_codes)

    val_clf_preds = dict(zip(val_qids, clf.predict(val_queries_de, top_m=10)))

    configs = [
        # (name, use_fixed_code, w_prior, w_clf, gate_mode)
        ("V3 Baseline (F1 Linear)", False, 0.0, 0.0, "none"),
        ("C1. + Fix ue/oe bug", True, 0.0, 0.0, "none"),
        ("C2. + Prior(0.10) [no gate]", True, 0.10, 0.0, "none"),
        ("C3. + Prior(0.10) [hard gate]", True, 0.10, 0.0, "hard"),
        ("C4. + Clf(0.25) [no gate]", True, 0.0, 0.25, "none"),
        ("C5. + Clf(0.25) [hard gate]", True, 0.0, 0.25, "hard"),
        ("C6. + Prior(0.08) + Clf(0.25) [hard gate]", True, 0.08, 0.25, "hard"),
        ("C7. + Prior(0.10) + Clf(0.35) [hard gate]", True, 0.10, 0.35, "hard"),
        ("C8. + Prior(0.10) + Clf(0.35) [soft gate]", True, 0.10, 0.35, "soft"),
        ("C9. + Prior(0.15) + Clf(0.50) [hard gate]", True, 0.15, 0.50, "hard"),
    ]

    header = (
        f"{'Config':44s} | "
        f"{'ALL F1@4':>8s} {'ALL F1@10':>9s} {'ALL R@20':>8s} | "
        f"{'Adapt(0.75) ALL':>15s} {'avgK':>5s} | "
        f"{'NoExp F1@10':>11s} {'NoExp Adapt':>11s} {'NoExp R@20':>10s}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))

    scored_cache = {}
    for name, ufc, wp, wc, gm in configs:
        scored = score_v3_with_code_signals(
            val_cands, de_map, fixed_code_index, clf.code_prior, val_clf_preds,
            use_fixed_code=ufc, w_prior=wp, w_clf=wc, gate_mode=gm,
        )
        scored_cache[name] = scored
        ranked_cits = to_citation_lists(scored)

        m_all_4 = evaluate_ranked_predictions(val_df, ranked_cits, top_k=4, law_citation_set=law_citation_set, verbose=False)
        m_all_10 = evaluate_ranked_predictions(val_df, ranked_cits, top_k=10, law_citation_set=law_citation_set, verbose=False)
        m_ne_10 = evaluate_ranked_predictions(val_noexp_df, ranked_cits, top_k=10, law_citation_set=law_citation_set, verbose=False)

        ad_all = eval_adaptive(val_df, scored, law_citation_set, ratio=0.75)
        ad_ne = eval_adaptive(val_noexp_df, scored, law_citation_set, ratio=0.75)

        print(
            f"{name:44s} | "
            f"{m_all_4['macro_f1']:8.4f} {m_all_10['macro_f1']:9.4f} {m_all_10['law_recall@20']:8.4f} | "
            f"{ad_all['f1']:15.4f} {ad_all['avg_k']:5.1f} | "
            f"{m_ne_10['macro_f1']:11.4f} {ad_ne['f1']:11.4f} {m_ne_10['law_recall@20']:10.4f}"
        )

    print("=" * len(header))

    # Per-query comparison: V3 Baseline vs C7 (hard gate) & C8 (soft gate) at Adapt(0.75)
    base_ad = eval_adaptive(val_df, scored_cache["V3 Baseline (F1 Linear)"], law_citation_set, ratio=0.75)["per_q"]
    c7_ad = eval_adaptive(val_df, scored_cache["C7. + Prior(0.10) + Clf(0.35) [hard gate]"], law_citation_set, ratio=0.75)["per_q"]
    c8_ad = eval_adaptive(val_df, scored_cache["C8. + Prior(0.10) + Clf(0.35) [soft gate]"], law_citation_set, ratio=0.75)["per_q"]

    print("\n=== Per-Query Adaptive(0.75) Comparison: V3 Baseline vs C7 (hard) vs C8 (soft) ===")
    print(f"{'QID':8s} {'NoExp':5s} | {'Base F1 (tp/k)':>16s} | {'C7 F1 (tp/k)':>16s} | {'C8 F1 (tp/k)':>16s} | {'Delta C7':>8s}")
    print("-" * 82)
    for qid, is_ne in zip(val_qids, val_noexp_mask):
        bf1, _, bk, btp, gl = base_ad[qid]
        c7f1, _, c7k, c7tp, _ = c7_ad[qid]
        c8f1, _, c8k, c8tp, _ = c8_ad[qid]
        tag = "YES" if is_ne else "no"
        print(
            f"{qid:8s} {tag:5s} | {bf1:6.4f} ({btp:2d}/{bk:2d})   | "
            f"{c7f1:6.4f} ({c7tp:2d}/{c7k:2d})   | {c8f1:6.4f} ({c8tp:2d}/{c8k:2d})   | {c7f1 - bf1:+8.4f}"
        )


if __name__ == "__main__":
    main()
