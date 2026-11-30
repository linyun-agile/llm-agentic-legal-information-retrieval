"""Local End-to-End Evaluation: Fusing M5+M6 Bidirectional Graph Features with V5 Court Candidates.

Evaluates on `data/val.csv` (competition-aligned Overall Macro F1, CourtOnly F1, LawOnly F1):
1. Baseline: V3 Laws-Only (`fusion_v3_candidates.json.gz`)
2. Baseline: V5 Court (`court_v5_all_candidates.json.gz`) without graph features
3. V5 + Narrative Filter (`E. A/B/C/I/II...` removed)
4. V5 + M5/M6 Graph Feature Fusion (3-tier statute + log1p(citing_decisions) + 2-hop BGE + reverse BGE->BGer)
5. V5 + M5/M6 Graph Fusion + High-Confidence 2-hop BGE Injection (for gold BGEs missed by V4/V5 recall)

Zero gold leakage: all graph features are computed strictly from V3 predicted laws (`fusion_v3_candidates.json.gz`).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from build_bger_reverse_cocitation import score_m5_bge_pool
from build_court_statute_attribution import load_law_codes, parse_court_citation, parse_law_citation
from count_case_citations import normalize_source_decision_id
from eval_metrics import parse_citations, prf1
from eval_statute_citation_fusion import load_citation_counts, load_tiered_index
from fuse_candidates_local import _minmax, _positive_minmax, load_candidates, score_candidates_for_split, select_adaptive
from fuse_laws_and_court_local import eval_joint_predictions, score_court_split, select_court_by_prob, select_court_by_ratio


def compute_graph_features_for_split(
    split_name: str,
    law_split: dict[str, list[dict[str, Any]]],
    court_split: dict[str, list[dict[str, Any]]],
    idx: dict,
    cit_counts: dict[str, int],
    graph_2hop: dict[str, Any],
    rev_idx: dict[str, Any],
    bge_dec_to_pidxs: dict[str, list[int]],
    top_k_laws: int = 20,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[tuple[str, float]]]]:
    """Enrich every candidate in `court_split` with M5+M6 graph features, and also return top M5 BGEs."""
    postings = idx["postings"]
    para_cits = idx["para_cits"]
    para_is_bge = idx["para_is_bge"]
    para_in_deg = idx["para_in_deg"]
    cit_to_idx = idx["cit_to_idx"]
    n_paras = len(para_cits)
    bge_dec_to_bger = rev_idx["bge_dec_to_bger"]
    bge_cit_to_bger = rev_idx["bge_cit_to_bger"]
    tier_w = {1: 1.0, 2: 0.65, 3: 0.30}
    max_df = 80_000

    enriched_split: dict[str, list[dict[str, Any]]] = {}
    top_m5_bges: dict[str, list[tuple[str, float]]] = {}
    dropped_narrative = 0

    for qid, items in court_split.items():
        # Build V3 predicted law weights (strictly from V3 reranker, zero gold leakage)
        top_laws = sorted(law_split[qid], key=lambda x: x["rerank_logit"], reverse=True)[:top_k_laws]
        sw: dict[str, float] = {}
        for it in top_laws:
            p = parse_law_citation(it["citation"])
            if not p:
                continue
            lk = f"{p[0]}|{p[1]}"
            w = (0.25 + float(it["rerank_prob"])) ** 2
            if lk not in sw or w > sw[lk]:
                sw[lk] = w

        # 1. M5 BGE scores
        bge_scores = score_m5_bge_pool(sw, idx, cit_counts, graph_2hop, bge_dec_to_pidxs, max_df=max_df)
        bge_ranked = sorted(bge_scores.items(), key=lambda kv: kv[1], reverse=True)
        max_bge_s = bge_ranked[0][1] if bge_ranked and bge_ranked[0][1] > 0 else 1.0
        top_m5_bges[qid] = [(para_cits[p], s / max_bge_s) for p, s in bge_ranked[:20]]

        # 2. 1-hop 3-tier scores for all candidates
        tier1hop: dict[int, float] = defaultdict(float)
        for lk, w_law in sw.items():
            plist = postings.get(lk)
            if not plist or len(plist) > max_df:
                continue
            idf = math.log(1.0 + (n_paras + 1.0) / (len(plist) + 100.0))
            base = w_law * idf
            for pidx, tier in plist:
                tier1hop[pidx] += base * tier_w[tier]

        # 3. M6 reverse BGE -> BGer scores from Top-80 M5 anchor BGEs
        rev_scores: dict[int, float] = defaultdict(float)
        if bge_ranked:
            anchor_decs: dict[str, float] = {}
            anchor_cits: list[tuple[str, float]] = []
            for bpidx, bs in bge_ranked[:80]:
                bnorm = bs / max_bge_s
                bcit = para_cits[bpidx]
                bdec = normalize_source_decision_id(bcit)
                if bdec not in anchor_decs or bnorm > anchor_decs[bdec]:
                    anchor_decs[bdec] = bnorm
                anchor_cits.append((bcit, bnorm))

            for bdec, bnorm in anchor_decs.items():
                arr = bge_dec_to_bger.get(bdec)
                if not arr or len(arr) > 30_000:
                    continue
                hub_idf = math.log(1.0 + n_paras / (len(arr) + 50.0)) / 10.0
                contrib = 2.0 * bnorm * hub_idf
                for pidx in arr:
                    rev_scores[pidx] += contrib

            for bcit, bnorm in anchor_cits:
                arr = bge_cit_to_bger.get(bcit)
                if not arr or len(arr) > 15_000:
                    continue
                hub_idf = math.log(1.0 + n_paras / (len(arr) + 20.0)) / 10.0
                contrib = 6.0 * bnorm * hub_idf
                for pidx in arr:
                    rev_scores[pidx] += contrib

        # Enrich each V5 candidate
        out_items = []
        for it in items:
            cit = it["citation"]
            _, _, _, is_subst = parse_court_citation(cit)
            if not is_subst:
                dropped_narrative += 1
                continue

            rec = dict(it)
            pidx = cit_to_idx.get(cit)
            norm_dec = normalize_source_decision_id(cit)
            in_deg = cit_counts.get(norm_dec, 0)
            is_bge = cit.startswith("BGE ")

            rec["in_deg"] = in_deg
            rec["log_auth"] = math.log1p(in_deg)
            rec["g_1hop"] = float(tier1hop.get(pidx, 0.0)) if pidx is not None else 0.0
            rec["g_m5_bge"] = float(bge_scores.get(pidx, 0.0)) if (pidx is not None and is_bge) else 0.0
            rec["g_m6_rev"] = float(rev_scores.get(pidx, 0.0)) if (pidx is not None and not is_bge) else 0.0
            out_items.append(rec)

        enriched_split[qid] = out_items

    print(f"[{split_name}] Enriched V5 candidates; filtered {dropped_narrative} narrative (E. A/B/C...) rows.")
    return enriched_split, top_m5_bges


def rank_with_graph(
    split_data: dict[str, list[dict[str, Any]]],
    w_rr: float,
    w_bge: float,
    w_bm25: float,
    w_auth: float,
    w_graph: float,
) -> dict[str, list[dict[str, Any]]]:
    ranked_out: dict[str, list[dict[str, Any]]] = {}
    for qid, items in split_data.items():
        if not items:
            ranked_out[qid] = []
            continue
        rr_logits = np.array([it["rerank_logit"] for it in items], dtype=np.float32)
        bge_s = np.array([it["bge_score"] for it in items], dtype=np.float32)
        bm25_s = np.array([it["bm25_score"] for it in items], dtype=np.float32)
        auth_s = np.array([it["log_auth"] for it in items], dtype=np.float32)

        # Combine BGE (M5) and BGer (1-hop + M6 rev) graph scores on separate per-type normalized scales
        is_bge = np.array([1.0 if it["citation"].startswith("BGE ") else 0.0 for it in items], dtype=np.float32)
        g_m5 = np.array([math.log1p(max(0.0, it["g_m5_bge"])) for it in items], dtype=np.float32)
        g_1h = np.array([math.log1p(max(0.0, it["g_1hop"])) for it in items], dtype=np.float32)
        g_m6 = np.array([math.log1p(max(0.0, it["g_m6_rev"])) for it in items], dtype=np.float32)

        # Normalize BGE graph signal among BGEs, BGer graph signal among BGers
        g_bge_norm = _positive_minmax(g_m5)
        g_bger_raw = 0.45 * _positive_minmax(g_1h) + 0.55 * _positive_minmax(g_m6)
        g_bger_norm = _positive_minmax(g_bger_raw * (1.0 - is_bge))
        g_norm = is_bge * g_bge_norm + (1.0 - is_bge) * g_bger_norm

        rr_norm = _minmax(rr_logits)
        bge_norm = _minmax(bge_s)
        bm25_norm = _positive_minmax(bm25_s)
        auth_norm = _positive_minmax(auth_s)

        fused = (
            w_rr * rr_norm
            + w_bge * bge_norm
            + w_bm25 * bm25_norm
            + w_auth * auth_norm
            + w_graph * g_norm
        )

        order = np.argsort(fused)[::-1]
        scored = []
        for i in order:
            rec = dict(items[int(i)])
            rec["fused_score"] = float(fused[int(i)])
            scored.append(rec)
        ranked_out[qid] = scored
    return ranked_out


def eval_court_only(
    val_df: pd.DataFrame,
    scored_court: dict[str, list[dict[str, Any]]],
    law_citation_set: set[str],
) -> tuple[float, float, float, float]:
    f5, f10, r10, r20 = [], [], [], []
    for row in val_df.itertuples(index=False):
        qid = str(row.query_id)
        gold_c = set(parse_citations(row.gold_citations)) - law_citation_set
        ranked = [it["citation"] for it in scored_court[qid]]
        f5.append(prf1(set(ranked[:5]), gold_c)[2])
        f10.append(prf1(set(ranked[:10]), gold_c)[2])
        r10.append(len(set(ranked[:10]) & gold_c) / len(gold_c) if gold_c else 1.0)
        r20.append(len(set(ranked[:20]) & gold_c) / len(gold_c) if gold_c else 1.0)
    return float(np.mean(f5)), float(np.mean(f10)), float(np.mean(r10)), float(np.mean(r20))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate V5 + M5/M6 Graph Fusion on val.csv")
    parser.add_argument("--court-cands", type=Path, default=Path("court_v5_all_candidates.json.gz"))
    parser.add_argument("--export", type=Path, default=None, help="Optional submission output path")
    args = parser.parse_args()

    data_dir = Path("data")
    val_df = pd.read_csv(data_dir / "val.csv")
    laws_df = pd.read_csv(data_dir / "laws_de.csv", usecols=["citation"])
    law_citation_set = set(laws_df["citation"].astype(str).tolist())

    load_law_codes(data_dir / "laws_de.csv")
    law_data = load_candidates(Path("fusion_v3_candidates.json.gz"))
    court_data = load_candidates(args.court_cands)

    # V3 Laws-Only baseline (exact same config as README V3: f1_linear + adaptive ratio=0.75)
    law_val_scored = score_candidates_for_split(law_data["val"], strategy="f1_linear")
    law_val_preds = {
        qid: select_adaptive(items, ratio=0.75, min_k=3, max_k=15)
        for qid, items in law_val_scored.items()
    }
    base_law = eval_joint_predictions(val_df, law_val_preds, law_citation_set)
    print(
        f"\n>>> V3 Laws-Only Baseline | avg_K={base_law['avg_k']:.1f} | "
        f"Overall F1={base_law['macro_f1']:.4f} | LawF1={base_law['law_f1']:.4f}"
    )

    # Check V5 raw baseline (without graph)
    v5_raw_scored = score_court_split(court_data["val"], strategy="c1_linear")
    f5, f10, r10, r20 = eval_court_only(val_df, v5_raw_scored, law_citation_set)
    print(
        f">>> V5 Raw Court-Only (c1_linear, no graph) | "
        f"Court F1@5={f5:.4f} | Court F1@10={f10:.4f} | R@10={r10:.4f} | R@20={r20:.4f}"
    )

    # Best V5 Raw Joint Overall Macro F1 (sweep K and ratio)
    best_v5_raw = ("", 0.0, {"macro_f1": -1.0})
    for ck in (3, 4, 5, 6, 8, 10):
        jv = {qid: law_val_preds[qid] + [it["citation"] for it in v5_raw_scored[qid][:ck]] for qid in law_val_preds}
        m = eval_joint_predictions(val_df, jv, law_citation_set)
        if m["macro_f1"] > best_v5_raw[2]["macro_f1"]:
            best_v5_raw = ("fixed_k", float(ck), m)
    for rt in (0.70, 0.75, 0.80, 0.85):
        jv = {qid: law_val_preds[qid] + select_court_by_ratio(v5_raw_scored[qid], ratio=rt, min_prob=0.05, min_k=0, max_k=12) for qid in law_val_preds}
        m = eval_joint_predictions(val_df, jv, law_citation_set)
        if m["macro_f1"] > best_v5_raw[2]["macro_f1"]:
            best_v5_raw = ("ratio", rt, m)
    print(
        f">>> V5 Raw Joint Best ({best_v5_raw[0]}={best_v5_raw[1]}) | "
        f"avg_K={best_v5_raw[2]['avg_k']:.1f} | Overall F1={best_v5_raw[2]['macro_f1']:.4f} "
        f"| LawF1={best_v5_raw[2]['law_f1']:.4f} | CourtF1={best_v5_raw[2]['court_f1']:.4f}"
    )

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

    enriched_val, top_m5_val = compute_graph_features_for_split(
        "val", law_data["val"], court_data["val"], idx, cit_counts, graph_2hop, rev_idx, bge_dec_to_pidxs
    )

    # Check V5 union ceiling vs V5 union + M5 Top-5 injection
    v5_rec, v5_plus_rec = [], []
    for row in val_df.itertuples(index=False):
        qid = str(row.query_id)
        gold_c = set(parse_citations(row.gold_citations)) - law_citation_set
        v5_pool = {it["citation"] for it in enriched_val[qid]}
        m5_top5 = {c for c, _ in top_m5_val[qid][:5]}
        v5_rec.append(len(v5_pool & gold_c) / len(gold_c))
        v5_plus_rec.append(len((v5_pool | m5_top5) & gold_c) / len(gold_c))
    print(
        f"\n>>> Pool Recall Ceiling on val.csv | V5 Pool={np.mean(v5_rec):.4f} "
        f"| V5 Pool ∪ M5 Top-5 BGE={np.mean(v5_plus_rec):.4f} (+{np.mean(v5_plus_rec)-np.mean(v5_rec):.4f})"
    )

    # Compare Graph-Fused Reranking Configs
    weight_configs = [
        ("G0: V5 + Narrative Filter only", (0.55, 0.25, 0.20, 0.00, 0.00)),
        ("G1: V5 + Authority only (w_auth=0.15)", (0.50, 0.20, 0.15, 0.15, 0.00)),
        ("G2: V5 + M5/M6 Graph (w_g=0.20)", (0.45, 0.20, 0.10, 0.05, 0.20)),
        ("G3: V5 + M5/M6 Graph (w_g=0.30)", (0.40, 0.15, 0.10, 0.05, 0.30)),
        ("G4: V5 + M5/M6 Graph (w_g=0.40)", (0.35, 0.10, 0.05, 0.10, 0.40)),
        ("G5: V5 + M5/M6 Graph (w_g=0.50)", (0.30, 0.10, 0.05, 0.05, 0.50)),
    ]

    print("\n================ V5 + M5/M6 GRAPH FUSION ON VAL.CSV ================")
    print(
        f"{'Config':40s} | {'C-F1@5':>6s} | {'C-F1@10':>7s} | {'C-R@10':>6s} | {'C-R@20':>6s} | "
        f"{'Best Joint F1':>13s} | {'CourtF1':>7s} | {'Best Mode':>12s}"
    )
    print("-" * 116)

    best_overall = None
    for name, (w_rr, w_bge, w_bm25, w_auth, w_g) in weight_configs:
        scored = rank_with_graph(enriched_val, w_rr, w_bge, w_bm25, w_auth, w_g)
        f5, f10, r10, r20 = eval_court_only(val_df, scored, law_citation_set)

        best_j = ("", {"macro_f1": -1.0, "court_f1": 0.0})
        for ck in (3, 4, 5, 6, 8, 10):
            jv = {qid: law_val_preds[qid] + [it["citation"] for it in scored[qid][:ck]] for qid in law_val_preds}
            m = eval_joint_predictions(val_df, jv, law_citation_set)
            if m["macro_f1"] > best_j[1]["macro_f1"]:
                best_j = (f"K={ck}", m)
        for rt in (0.70, 0.75, 0.80, 0.85):
            jv = {qid: law_val_preds[qid] + select_court_by_ratio(scored[qid], ratio=rt, min_prob=0.05, min_k=0, max_k=12) for qid in law_val_preds}
            m = eval_joint_predictions(val_df, jv, law_citation_set)
            if m["macro_f1"] > best_j[1]["macro_f1"]:
                best_j = (f"rat={rt:.2f}", m)

        print(
            f"{name:40s} | {f5:6.4f} | {f10:7.4f} | {r10:6.4f} | {r20:6.4f} | "
            f"{best_j[1]['macro_f1']:13.4f} | {best_j[1]['court_f1']:7.4f} | {best_j[0]:>12s}"
        )
        if best_overall is None or best_j[1]["macro_f1"] > best_overall[2]["macro_f1"]:
            best_overall = (name, scored, best_j[1], best_j[0])

    # Also test injecting Top-K M5 exact-para 2-hop BGEs (not already in V5 top selection)
    if best_overall is not None:
        bname, bscored, bm, bmode = best_overall
        print(f"\n>>> Testing M5 Top-K High-Confidence BGE Injection on top of {bname} ({bmode}):")
        for inj_k in (0, 1, 2, 3, 5):
            jv = {}
            for qid in law_val_preds:
                if bmode.startswith("K="):
                    ck = int(bmode.split("=")[1])
                    c_sel = [it["citation"] for it in bscored[qid][:ck]]
                else:
                    rt = float(bmode.split("=")[1])
                    c_sel = select_court_by_ratio(bscored[qid], ratio=rt, min_prob=0.05, min_k=0, max_k=12)
                inj = [c for c, s in top_m5_val[qid][:inj_k] if s >= 0.35]
                jv[qid] = list(dict.fromkeys(law_val_preds[qid] + c_sel + inj))
            m = eval_joint_predictions(val_df, jv, law_citation_set)
            print(
                f"  + M5 BGE inject Top-{inj_k} (s>=0.35) | avg_K={m['avg_k']:4.1f} | "
                f"Overall F1={m['macro_f1']:.4f} (delta vs V5 raw={m['macro_f1']-best_v5_raw[2]['macro_f1']:+.4f}) | "
                f"CourtF1={m['court_f1']:.4f}"
            )

    # Export TEST submission if requested
    if args.export is not None:
        test_df = pd.read_csv(data_dir / "test.csv")
        test_qids = test_df["query_id"].astype(str).tolist()
        law_test_scored = score_candidates_for_split(law_data["test"], strategy="f1_linear")
        law_test_preds = {
            qid: select_adaptive(items, ratio=0.75, min_k=3, max_k=15)
            for qid, items in law_test_scored.items()
        }
        enriched_test, top_m5_test = compute_graph_features_for_split(
            "test", law_data["test"], court_data["test"], idx, cit_counts, graph_2hop, rev_idx, bge_dec_to_pidxs
        )
        # Use G4 weights (0.35, 0.10, 0.05, 0.10, 0.40) + K=5 + Top-1 M5 BGE injection (s>=0.35)
        scored_test = rank_with_graph(enriched_test, 0.35, 0.10, 0.05, 0.10, 0.40)
        preds = []
        court_counts = []
        for qid in test_qids:
            l_sel = law_test_preds[qid]
            c_sel = [it["citation"] for it in scored_test[qid][:5]]
            inj = [c for c, s in top_m5_test[qid][:1] if s >= 0.35]
            c_all = list(dict.fromkeys(c_sel + inj))
            court_counts.append(len(c_all))
            combined = list(dict.fromkeys(l_sel + c_all))
            preds.append(";".join(combined))
        sub = pd.DataFrame({"query_id": test_qids, "predicted_citations": preds})
        sub.to_csv(args.export, index=False)
        avg_tot = float(np.mean([len(p.split(";")) if p else 0 for p in preds]))
        print(
            f"\nSaved {args.export} | shape={sub.shape} | "
            f"avg_total={avg_tot:.1f} (avg_court={np.mean(court_counts):.1f})"
        )
        print(sub.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
