"""Fuse V3+C7+NoiseFilter Laws with V5+M5/M6 Bidirectional Statute-Case Graph.

Compares on val.csv:
  1. Old V3 Laws + V5 Graph (exact submission_v5_graph.csv baseline, val=0.1473)
  2. New V3_C7_Clean Laws + V5 Graph (using original graph seeds)
  3. New V3_C7_Clean Laws + V5 Graph (using cleaned V3_C7_Clean top-20 fused laws as graph seeds!)
And checks court truncation (K=2, 3, 4, 5 & adaptive ratio) so we balance Public & Private precision/recall!
Exports `submission_v5_graph_c7_clean.csv`.
"""

from __future__ import annotations

import math
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from baseline_bm25_laws import DATA_DIR, build_law_texts
from build_bger_reverse_cocitation import score_m5_bge_pool
from build_court_statute_attribution import load_law_codes, parse_court_citation, parse_law_citation
from count_case_citations import normalize_source_decision_id
from eval_statute_citation_fusion import load_citation_counts, load_tiered_index
from eval_v3_codeprior_local import CANDS_PATH, score_v3_with_code_signals
from exp_v07_decompound_codeprior_laws import (
    DualRidgeLawCodeClassifier,
    FixedLawCodeEntityIndex,
    GermanDecompounder,
    extract_gold_law_codes,
)
from exp_v08_noise_filter_laws import apply_noise_to_v3, classify_noise_flags
from fuse_candidates_local import load_candidates, score_candidates_for_split, select_adaptive
from fuse_laws_and_court_local import eval_joint_predictions, select_court_by_ratio
from fuse_v5_with_graph_local import (
    compute_graph_features_for_split,
    eval_court_only,
    rank_with_graph,
)

QUERIES_DE_PATH = Path("queries_de.csv")
COURT_CANDS_PATH = Path("court_v5_all_candidates.json.gz")
OUT_PATH = Path("submission_v5_graph_c7_clean.csv")


def compute_graph_with_clean_seeds(
    split_name: str,
    clean_law_split: dict[str, list[dict[str, Any]]],
    court_split: dict[str, list[dict[str, Any]]],
    idx: dict,
    cit_counts: dict[str, int],
    graph_2hop: dict[str, Any],
    rev_idx: dict[str, Any],
    bge_dec_to_pidxs: dict[str, list[int]],
    top_k_laws: int = 20,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[tuple[str, float]]]]:
    """Same as compute_graph_features_for_split, but seeds graph with cleaned V3+C7 fused top-20 laws."""
    postings = idx["postings"]
    para_cits = idx["para_cits"]
    cit_to_idx = idx["cit_to_idx"]
    n_paras = len(para_cits)
    bge_dec_to_bger = rev_idx["bge_dec_to_bger"]
    bge_cit_to_bger = rev_idx["bge_cit_to_bger"]
    tier_w = {1: 1.0, 2: 0.65, 3: 0.30}
    max_df = 80_000

    enriched_split: dict[str, list[dict[str, Any]]] = {}
    top_m5_bges: dict[str, list[tuple[str, float]]] = {}

    for qid, items in court_split.items():
        # clean_law_split[qid] is already sorted descending by fused_score & noise-filtered!
        top_laws = clean_law_split[qid][:top_k_laws]
        sw: dict[str, float] = {}
        for it in top_laws:
            p = parse_law_citation(it["citation"])
            if not p:
                continue
            lk = f"{p[0]}|{p[1]}"
            # Combine rerank_prob with explicit citation / C7 fused boost
            w = (0.25 + float(it["rerank_prob"])) ** 2
            if it.get("cit_score", 0.0) >= 0.9:
                w = max(w, 1.25)
            if lk not in sw or w > sw[lk]:
                sw[lk] = w

        bge_scores = score_m5_bge_pool(sw, idx, cit_counts, graph_2hop, bge_dec_to_pidxs, max_df=max_df)
        bge_ranked = sorted(bge_scores.items(), key=lambda kv: kv[1], reverse=True)
        max_bge_s = bge_ranked[0][1] if bge_ranked and bge_ranked[0][1] > 0 else 1.0
        top_m5_bges[qid] = [(para_cits[p], s / max_bge_s) for p, s in bge_ranked[:20]]

        tier1hop: dict[int, float] = defaultdict(float)
        for lk, w_law in sw.items():
            plist = postings.get(lk)
            if not plist or len(plist) > max_df:
                continue
            idf = math.log(1.0 + (n_paras + 1.0) / (len(plist) + 100.0))
            base = w_law * idf
            for pidx, tier in plist:
                tier1hop[pidx] += base * tier_w[tier]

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

        out_items = []
        for it in items:
            cit = it["citation"]
            _, _, _, is_subst = parse_court_citation(cit)
            if not is_subst:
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

    return enriched_split, top_m5_bges


def main() -> None:
    print("Loading data & candidates...")
    laws_df = pd.read_csv(DATA_DIR / "laws_de.csv")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    q_de_df = pd.read_csv(QUERIES_DE_PATH)
    de_map = dict(zip(q_de_df["query_id"].astype(str), q_de_df["query_de"].astype(str)))

    citations = laws_df["citation"].astype(str).tolist()
    law_citation_set = set(citations)
    law_texts = build_law_texts(laws_df)
    load_law_codes(DATA_DIR / "laws_de.csv")

    law_data = load_candidates(CANDS_PATH)
    court_data = load_candidates(COURT_CANDS_PATH)

    # Build V3 + C7 + NoiseFilter laws for val & test
    flags = classify_noise_flags(laws_df)
    cit_to_flags = {
        citations[i]: (
            bool(flags["n1_giant"][i]),
            bool(flags["n1_numsr"][i]),
            bool(flags["n2_empty"][i]),
            bool(flags["n3_boiler"][i]),
        )
        for i in range(len(citations))
    }

    fixed_code_index = FixedLawCodeEntityIndex(citations)
    decompounder = GermanDecompounder(law_texts, min_df=8)
    clf = DualRidgeLawCodeClassifier(
        tokenizer=decompounder.tokenize_word_and_decomp, min_code_count=3, lam=2.0
    ).fit(train_df["query"].astype(str).tolist(), extract_gold_law_codes(train_df, law_citation_set))

    val_qids = val_df["query_id"].astype(str).tolist()
    test_qids = test_df["query_id"].astype(str).tolist()
    val_clf_preds = dict(zip(val_qids, clf.predict([de_map[q] for q in val_qids], top_m=10)))
    test_clf_preds = dict(zip(test_qids, clf.predict([de_map[q] for q in test_qids], top_m=10)))

    # Old V3 laws
    old_law_val = score_candidates_for_split(law_data["val"], strategy="f1_linear")
    old_law_val_preds = {q: select_adaptive(items, ratio=0.75, min_k=3, max_k=15) for q, items in old_law_val.items()}

    # New V3 + C7 + Clean laws
    new_law_val_c7 = score_v3_with_code_signals(
        law_data["val"], de_map, fixed_code_index, clf.code_prior, val_clf_preds,
        use_fixed_code=True, w_prior=0.10, w_clf=0.35, gate_mode="hard",
    )
    new_law_val_clean = apply_noise_to_v3(new_law_val_c7, cit_to_flags, 1, 1, 1, 1, hard_drop=True)
    new_law_val_preds = {q: select_adaptive(items, ratio=0.75, min_k=3, max_k=15) for q, items in new_law_val_clean.items()}

    new_law_test_c7 = score_v3_with_code_signals(
        law_data["test"], de_map, fixed_code_index, clf.code_prior, test_clf_preds,
        use_fixed_code=True, w_prior=0.10, w_clf=0.35, gate_mode="hard",
    )
    new_law_test_clean = apply_noise_to_v3(new_law_test_c7, cit_to_flags, 1, 1, 1, 1, hard_drop=True)
    new_law_test_preds = {q: select_adaptive(items, ratio=0.75, min_k=3, max_k=15) for q, items in new_law_test_clean.items()}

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

    # Enrich VAL with both Old Seeds and Clean C7 Seeds
    enr_val_old, m5_val_old = compute_graph_features_for_split(
        "val_oldseed", law_data["val"], court_data["val"], idx, cit_counts, graph_2hop, rev_idx, bge_dec_to_pidxs
    )
    enr_val_new, m5_val_new = compute_graph_with_clean_seeds(
        "val_newseed", new_law_val_clean, court_data["val"], idx, cit_counts, graph_2hop, rev_idx, bge_dec_to_pidxs
    )

    # G4 weights from submission_v5_graph.csv
    sc_val_old = rank_with_graph(enr_val_old, 0.35, 0.10, 0.05, 0.10, 0.40)
    sc_val_new = rank_with_graph(enr_val_new, 0.35, 0.10, 0.05, 0.10, 0.40)

    print("\n================ COURT-ONLY COMPARISON (G4 weights) ================")
    for label, sc in [("Old V3 Rerank Graph Seeds", sc_val_old), ("New V3+C7+Clean Graph Seeds", sc_val_new)]:
        f5, f10, r10, r20 = eval_court_only(val_df, sc, law_citation_set)
        print(f"  {label:30s} | Court F1@5={f5:.4f} | F1@10={f10:.4f} | R@10={r10:.4f} | R@20={r20:.4f}")

    print("\n================ JOINT (LAWS + COURT) ABLATION ON VAL.CSV ================")
    print(f"{'Config':54s} | {'Overall F1':>10s} | {'LawF1':>7s} | {'CourtF1':>7s} | {'avgK':>5s}")
    print("-" * 96)

    def eval_cfg(label: str, lpreds: dict, cscored: dict, m5map: dict, mode: str, inj_k: int = 1):
        jv = {}
        for qid in val_qids:
            if mode == "none":
                c_sel = []
            elif mode.startswith("K="):
                ck = int(mode.split("=")[1])
                c_sel = [it["citation"] for it in cscored[qid][:ck]]
            elif mode.startswith("rat="):
                rt = float(mode.split("=")[1])
                c_sel = select_court_by_ratio(cscored[qid], ratio=rt, min_prob=0.05, min_k=0, max_k=8)
            else:
                raise ValueError(mode)
            inj = [c for c, s in m5map[qid][:inj_k] if s >= 0.35] if inj_k > 0 else []
            jv[qid] = list(dict.fromkeys(lpreds[qid] + c_sel + inj))
        m = eval_joint_predictions(val_df, jv, law_citation_set)
        print(f"{label:54s} | {m['macro_f1']:10.4f} | {m['law_f1']:7.4f} | {m['court_f1']:7.4f} | {m['avg_k']:5.1f}")
        return m

    eval_cfg("0. Old V3 Laws Only", old_law_val_preds, sc_val_old, m5_val_old, "none", 0)
    eval_cfg("1. Old V3 + V5_Graph (K=5 + M5 Top-1) [v5_graph LB]", old_law_val_preds, sc_val_old, m5_val_old, "K=5", 1)
    eval_cfg("2. New V3_C7_Clean Laws Only [0.12916/0.11488 LB]", new_law_val_preds, sc_val_old, m5_val_old, "none", 0)
    eval_cfg("3a. New Laws + OldSeed Graph (K=5 + M5 Top-1)", new_law_val_preds, sc_val_old, m5_val_old, "K=5", 1)
    eval_cfg("3b. New Laws + OldSeed Graph (K=3 + M5 Top-1)", new_law_val_preds, sc_val_old, m5_val_old, "K=3", 1)
    eval_cfg("3c. New Laws + OldSeed Graph (K=2 + M5 Top-1)", new_law_val_preds, sc_val_old, m5_val_old, "K=2", 1)
    eval_cfg("3d. New Laws + OldSeed Graph (rat=0.80 + M5 Top-1)", new_law_val_preds, sc_val_old, m5_val_old, "rat=0.80", 1)
    eval_cfg("4a. New Laws + CleanSeed Graph (K=5 + M5 Top-1)", new_law_val_preds, sc_val_new, m5_val_new, "K=5", 1)
    eval_cfg("4b. New Laws + CleanSeed Graph (K=3 + M5 Top-1)", new_law_val_preds, sc_val_new, m5_val_new, "K=3", 1)
    eval_cfg("4c. New Laws + CleanSeed Graph (K=2 + M5 Top-1)", new_law_val_preds, sc_val_new, m5_val_new, "K=2", 1)
    eval_cfg("4d. New Laws + CleanSeed Graph (rat=0.80 + M5 Top-1)", new_law_val_preds, sc_val_new, m5_val_new, "rat=0.80", 1)
    eval_cfg("4e. New Laws + CleanSeed Graph (rat=0.85 + M5 Top-1)", new_law_val_preds, sc_val_new, m5_val_new, "rat=0.85", 1)

    # Also build TEST with CleanSeed Graph + G4, and export K=5 + M5 Top-1 (exact v5_graph court config)
    # Wait: let's check both K=5 and K=3/rat=0.80; export the highest-val clean one!
    enr_test_new, m5_test_new = compute_graph_with_clean_seeds(
        "test_newseed", new_law_test_clean, court_data["test"], idx, cit_counts, graph_2hop, rev_idx, bge_dec_to_pidxs
    )
    sc_test_new = rank_with_graph(enr_test_new, 0.35, 0.10, 0.05, 0.10, 0.40)

    # Export exact v5_graph court slot (K=5 + M5 Top-1) AND a tighter high-precision version (K=3 + M5 Top-1)
    for out_p, ck in [(OUT_PATH, 5), (Path("submission_v5_graph_c7_clean_k3.csv"), 3)]:
        preds = []
        court_counts = []
        for qid in test_qids:
            l_sel = new_law_test_preds[qid]
            c_sel = [it["citation"] for it in sc_test_new[qid][:ck]]
            inj = [c for c, s in m5_test_new[qid][:1] if s >= 0.35]
            c_all = list(dict.fromkeys(c_sel + inj))
            court_counts.append(len(c_all))
            combined = list(dict.fromkeys(l_sel + c_all))
            preds.append(";".join(combined))
        sub = pd.DataFrame({"query_id": test_qids, "predicted_citations": preds})
        sub.to_csv(out_p, index=False)
        avg_tot = float(np.mean([len(p.split(";")) for p in preds]))
        print(f"Saved {out_p} | shape={sub.shape} | avg_total={avg_tot:.1f} (avg_court={np.mean(court_counts):.1f})")


if __name__ == "__main__":
    main()
