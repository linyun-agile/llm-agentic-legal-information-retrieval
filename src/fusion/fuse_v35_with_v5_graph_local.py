"""Fuse V3.5 Clean Reranked Laws (`fusion_v35_clean_candidates.json.gz`) with V5 M5/M6 Graph.

Evaluates V3.5 Laws-Only & Joint V3.5 + V5_Graph on val.csv, compares directly against
V3_C7_Clean (`0.1416` laws-only / `0.1568` K=5+1 / `0.1599` K=2+1), and exports
`submission_v35_graph_k5.csv` and `submission_v35_graph_k2.csv`.
"""

from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from baseline_bm25_laws import DATA_DIR
from build_court_statute_attribution import load_law_codes
from count_case_citations import normalize_source_decision_id
from eval_metrics import evaluate_ranked_predictions, parse_citations, prf1
from eval_statute_citation_fusion import load_citation_counts, load_tiered_index
from fuse_candidates_local import _minmax, _positive_minmax, load_candidates, select_adaptive
from fuse_laws_and_court_local import eval_joint_predictions
from fuse_v5_graph_with_v3_c7_clean import compute_graph_with_clean_seeds
from fuse_v5_with_graph_local import eval_court_only, rank_with_graph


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

V35_CANDS_PATH = Path("fusion_v35_clean_candidates.json.gz")
COURT_CANDS_PATH = Path("court_v5_all_candidates.json.gz")


def eval_laws_adapt(val_df, scored_map, law_citation_set, ratio=0.75):
    f1s, lf1s, ks = [], [], []
    for row in val_df.itertuples(index=False):
        qid = str(row.query_id)
        gold = set(parse_citations(row.gold_citations))
        sel = select_adaptive(scored_map[qid], ratio=ratio, min_k=3, max_k=15)
        ks.append(len(sel))
        f1s.append(prf1(set(sel), gold)[2])
        lf1s.append(prf1(set(sel) & law_citation_set, gold & law_citation_set)[2])
    return float(np.mean(f1s)), float(np.mean(lf1s)), float(np.mean(ks))


def main() -> None:
    print("Loading V3.5 clean candidates & court data...")
    v35 = load_candidates(V35_CANDS_PATH)
    court_data = load_candidates(COURT_CANDS_PATH)
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    laws_df = pd.read_csv(DATA_DIR / "laws_de.csv", usecols=["citation"])
    law_citation_set = set(laws_df["citation"].astype(str).tolist())
    load_law_codes(DATA_DIR / "laws_de.csv")

    val_qids = val_df["query_id"].astype(str).tolist()
    test_qids = test_df["query_id"].astype(str).tolist()

    print("\n================ V3.5 CLEAN LAWS-ONLY WEIGHT CHECK (val.csv) ================")
    law_cfgs = [
        ("L1: bm25=0.20, decomp=0.00, pr=0.10, clf=0.35", (0.20, 0.00, 0.10, 0.35)),
        ("L2: bm25=0.14, decomp=0.06, pr=0.10, clf=0.35", (0.14, 0.06, 0.10, 0.35)),
        ("L3: bm25=0.12, decomp=0.08, pr=0.10, clf=0.35", (0.12, 0.08, 0.10, 0.35)),
        ("L4: bm25=0.14, decomp=0.06, pr=0.12, clf=0.40", (0.14, 0.06, 0.12, 0.40)),
        ("L5: bm25=0.20, decomp=0.00, pr=0.12, clf=0.40", (0.20, 0.00, 0.12, 0.40)),
    ]
    best_cfg = None
    best_f1 = -1.0
    for label, (wb, wd, wp, wc) in law_cfgs:
        sc = score_v35_split(v35["val"], w_bm25=wb, w_decomp=wd, w_prior=wp, w_clf=wc)
        rc = {q: [it["citation"] for it in items] for q, items in sc.items()}
        m10 = evaluate_ranked_predictions(val_df, rc, top_k=10, law_citation_set=law_citation_set, verbose=False)
        af1, alf1, ak = eval_laws_adapt(val_df, sc, law_citation_set, ratio=0.75)
        print(
            f"  {label:46s} | F1@10={m10['macro_f1']:.4f} | LawR@20={m10['law_recall@20']:.4f} "
            f"| Adapt(0.75)={af1:.4f} (LawF1={alf1:.4f}, avgK={ak:.1f})"
        )
        if af1 > best_f1:
            best_f1 = af1
            best_cfg = (label, (wb, wd, wp, wc))

    print(f"\n>>> Best V3.5 Laws Config: {best_cfg[0]} (val Adapt={best_f1:.4f})")
    wb, wd, wp, wc = best_cfg[1]
    val_laws_scored = score_v35_split(v35["val"], w_bm25=wb, w_decomp=wd, w_prior=wp, w_clf=wc)
    test_laws_scored = score_v35_split(v35["test"], w_bm25=wb, w_decomp=wd, w_prior=wp, w_clf=wc)

    val_law_preds = {q: select_adaptive(items, ratio=0.75, min_k=3, max_k=15) for q, items in val_laws_scored.items()}
    test_law_preds = {q: select_adaptive(items, ratio=0.75, min_k=3, max_k=15) for q, items in test_laws_scored.items()}

    # Load M5+M6 graph assets
    cit_counts = load_citation_counts(Path("court_case_citations_v1.csv.gz"))
    idx = load_tiered_index(Path("court_paragraph_statutes_v1.csv.gz"), cit_counts)
    with Path("statute_bge_2hop_v1.pkl").open("rb") as f:
        graph_2hop = pickle.load(f)
    with Path("bge_to_bger_reverse_v1.pkl").open("rb") as f:
        rev_idx = pickle.load(f)

    bge_dec_to_pidxs: dict[str, list[int]] = defaultdict(list)
    for pidx, (cit, is_b) in enumerate(zip(idx["para_cits"], idx["para_is_bge"])):
        if is_b:
            bge_dec_to_pidxs[normalize_source_decision_id(cit)].append(pidx)

    enr_val, m5_val = compute_graph_with_clean_seeds(
        "val_v35", val_laws_scored, court_data["val"], idx, cit_counts, graph_2hop, rev_idx, bge_dec_to_pidxs
    )
    sc_val_court = rank_with_graph(enr_val, 0.35, 0.10, 0.05, 0.10, 0.40)

    f5, f10, r10, r20 = eval_court_only(val_df, sc_val_court, law_citation_set)
    print(f"\n>>> V3.5 Seed Court-Only (G4) | F1@5={f5:.4f} | F1@10={f10:.4f} | R@10={r10:.4f} | R@20={r20:.4f}")

    print("\n================ JOINT V3.5 CLEAN LAWS + V5 GRAPH (val.csv) ================")
    for ck in (2, 3, 4, 5):
        jv = {}
        for qid in val_qids:
            c_sel = [it["citation"] for it in sc_val_court[qid][:ck]]
            inj = [c for c, s in m5_val[qid][:1] if s >= 0.35]
            jv[qid] = list(dict.fromkeys(val_law_preds[qid] + c_sel + inj))
        m = eval_joint_predictions(val_df, jv, law_citation_set)
        print(
            f"  V3.5 + Graph (K={ck} + M5 Top-1) | Overall F1={m['macro_f1']:.4f} "
            f"| LawF1={m['law_f1']:.4f} | CourtF1={m['court_f1']:.4f} | avgK={m['avg_k']:.1f}"
        )

    # Build TEST
    enr_test, m5_test = compute_graph_with_clean_seeds(
        "test_v35", test_laws_scored, court_data["test"], idx, cit_counts, graph_2hop, rev_idx, bge_dec_to_pidxs
    )
    sc_test_court = rank_with_graph(enr_test, 0.35, 0.10, 0.05, 0.10, 0.40)

    for out_name, ck in [("submission_v35_graph_k2.csv", 2), ("submission_v35_graph_k5.csv", 5)]:
        preds = []
        cc = []
        for qid in test_qids:
            l_sel = test_law_preds[qid]
            c_sel = [it["citation"] for it in sc_test_court[qid][:ck]]
            inj = [c for c, s in m5_test[qid][:1] if s >= 0.35]
            c_all = list(dict.fromkeys(c_sel + inj))
            cc.append(len(c_all))
            preds.append(";".join(list(dict.fromkeys(l_sel + c_all))))
        pd.DataFrame({"query_id": test_qids, "predicted_citations": preds}).to_csv(out_name, index=False)
        avg_t = float(np.mean([len(p.split(";")) for p in preds]))
        print(f"Saved {out_name} | avg_total={avg_t:.1f} (avg_court={np.mean(cc):.1f})")


if __name__ == "__main__":
    main()
