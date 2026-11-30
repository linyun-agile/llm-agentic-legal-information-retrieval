"""Build & evaluate Reverse BGE -> BGer Co-Citation Index (M6).

Goal:
Lift the BGer pool (`R@100 / R@500 / R@1k / R@5k` & `MedRank`) just as M5 lifted BGE.

Mechanism:
1. Single streaming pass over `data/court_considerations.csv`:
   For every substantive BGer paragraph `p`, extract all cited BGE decisions
   (`BGE / ATF / DTF <vol> <part> <page>`) and exact BGE considerations
   (`... E. / consid. <x.y>`).
   Store compact `array('I')` inverted lists:
     - `bge_dec_to_bger`: `bge_dec -> [bger_pidx, ...]`
     - `bge_cit_to_bger`: `bge_cit -> [bger_pidx, ...]`
   Save to `bge_to_bger_reverse_v1.pkl`.
2. At query time (M6):
   - Stage 1 (M5 BGE Pool): score BGE paragraphs via 1-hop 3-tier + authority + 2-hop BGE co-citation.
     Take top anchor BGEs (both top anchor BGE decisions and top anchor BGE paragraphs).
   - Stage 2 (M6 BGer Pool): combine each BGer paragraph's:
       * 1-hop 3-tier statute score * (1 + alpha * log1p(bger_in_deg))
       * Reverse co-citation score from Stage 1's top anchor BGEs (weighted by anchor BGE
         score and damped by BGE hubness `1 / log1p(df_bge)` so specific leading cases like
         `BGE 137 IV 122` beat generic hubs like `BGE 133 II 249`!).
   - Stage 3 (Quota-Balanced Combined Pool): merge BGE pool + BGer pool with clean per-pool
     normalization/quota so BGE never crowds out BGer.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import pickle
import sys
import time
from array import array
from collections import defaultdict
from pathlib import Path
from typing import Any

csv.field_size_limit(sys.maxsize)

from build_bge_2hop_cocitation import BGE_WITH_E_RE
from build_court_statute_attribution import load_law_codes, parse_law_citation
from count_case_citations import normalize_source_decision_id
from eval_statute_citation_fusion import load_citation_counts, load_tiered_index


def build_reverse_index(
    court_csv: Path,
    cit_to_idx: dict[str, int],
    para_is_bge: bytearray,
    out_path: Path,
) -> dict[str, Any]:
    t0 = time.time()
    dec_lists: dict[str, list[int]] = defaultdict(list)
    cit_lists: dict[str, list[int]] = defaultdict(list)

    total_rows = 0
    bger_rows_with_bge = 0

    with court_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            total_rows += 1
            cit = r["citation"].strip()
            pidx = cit_to_idx.get(cit)
            # Only index substantive BGer paragraphs (already filtered in cit_to_idx)
            if pidx is not None and not para_is_bge[pidx]:
                text = r["text"]
                if "BGE" in text or "ATF" in text or "DTF" in text:
                    decs_seen: set[str] = set()
                    cits_seen: set[str] = set()
                    for m in BGE_WITH_E_RE.finditer(text):
                        b_dec = f"BGE {m.group(1)} {m.group(2)} {m.group(3)}"
                        decs_seen.add(b_dec)
                        e_num = m.group(4)
                        if e_num:
                            cits_seen.add(f"{b_dec} E. {e_num}")
                    if decs_seen:
                        bger_rows_with_bge += 1
                        for bd in decs_seen:
                            dec_lists[bd].append(pidx)
                        for bc in cits_seen:
                            cit_lists[bc].append(pidx)

            if total_rows % 500_000 == 0:
                print(
                    f"  Scanned {total_rows:,} rows ({bger_rows_with_bge:,} BGer paras citing BGE) "
                    f"in {time.time() - t0:.1f}s",
                    flush=True,
                )

    bge_dec_to_bger = {k: array("I", v) for k, v in dec_lists.items()}
    bge_cit_to_bger = {k: array("I", v) for k, v in cit_lists.items()}

    obj = {
        "bge_dec_to_bger": bge_dec_to_bger,
        "bge_cit_to_bger": bge_cit_to_bger,
        "bger_rows_with_bge": bger_rows_with_bge,
    }
    with out_path.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Built reverse BGE->BGer index in {time.time() - t0:.1f}s: "
        f"{len(bge_dec_to_bger):,} BGE decs, {len(bge_cit_to_bger):,} BGE paras, "
        f"{bger_rows_with_bge:,} BGer paras citing >=1 BGE. Saved {out_path} ({size_mb:.1f} MB)"
    )
    return obj


def score_m5_bge_pool(
    sw: dict[str, float],
    idx: dict,
    cit_counts: dict[str, int],
    graph_2hop: dict[str, Any],
    bge_dec_to_pidxs: dict[str, list[int]],
    max_df: int = 80_000,
) -> dict[int, float]:
    """Compute M5 scores for all BGE paragraphs."""
    postings = idx["postings"]
    para_is_bge = idx["para_is_bge"]
    para_in_deg = idx["para_in_deg"]
    cit_to_idx = idx["cit_to_idx"]
    n_paras = len(idx["para_cits"])
    dec_edges = graph_2hop["dec_edges"]
    cit_edges = graph_2hop["cit_edges"]
    tier_w = {1: 1.0, 2: 0.65, 3: 0.30}

    bge_scores: dict[int, float] = defaultdict(float)

    # 1-hop
    for lk, w_law in sw.items():
        plist = postings.get(lk)
        if not plist or len(plist) > max_df:
            continue
        idf = math.log(1.0 + (n_paras + 1.0) / (len(plist) + 100.0))
        base = w_law * idf
        for pidx, tier in plist:
            if para_is_bge[pidx]:
                bge_scores[pidx] += base * tier_w[tier]

    for pidx in list(bge_scores.keys()):
        bge_scores[pidx] *= 1.0 + 1.0 * math.log1p(para_in_deg[pidx])

    # 2-hop BGE dec + exact para
    for lk, w_law in sw.items():
        plist = postings.get(lk)
        df = len(plist) if plist else 100
        if df > max_df:
            continue
        idf = math.log(1.0 + (n_paras + 1.0) / (df + 100.0))

        if lk in dec_edges:
            for b_dec, co_cnt in dec_edges[lk]:
                if co_cnt < 2:
                    continue
                b_deg = cit_counts.get(b_dec, 1)
                spec = co_cnt / (b_deg + 15.0)
                hop_score = 4.0 * w_law * idf * math.log1p(co_cnt) * (0.3 + 2.5 * spec)
                for pidx in bge_dec_to_pidxs.get(b_dec, ()):
                    bge_scores[pidx] += hop_score

        if lk in cit_edges:
            for b_cit, co_cnt in cit_edges[lk]:
                pidx = cit_to_idx.get(b_cit)
                if pidx is None:
                    continue
                b_dec = normalize_source_decision_id(b_cit)
                b_deg = cit_counts.get(b_dec, 1)
                spec = co_cnt / (b_deg + 10.0)
                hop_score = 12.0 * w_law * idf * math.log1p(co_cnt) * (0.5 + 3.0 * spec)
                bge_scores[pidx] += hop_score

    return bge_scores


def run_bger_and_combined_eval(
    title: str,
    idx: dict,
    cit_counts: dict[str, int],
    graph_2hop: dict[str, Any],
    rev_idx: dict[str, Any],
    bge_dec_to_pidxs: dict[str, list[int]],
    queries: list[tuple[str, list[tuple[str, float]], list[int]]],
) -> None:
    postings = idx["postings"]
    para_cits = idx["para_cits"]
    para_is_bge = idx["para_is_bge"]
    para_in_deg = idx["para_in_deg"]
    n_paras = len(para_cits)
    bge_dec_to_bger = rev_idx["bge_dec_to_bger"]
    bge_cit_to_bger = rev_idx["bge_cit_to_bger"]
    tier_w = {1: 1.0, 2: 0.65, 3: 0.30}
    max_df = 80_000

    tot_gold = sum(len(gc) for _, _, gc in queries)
    tot_bge = sum(1 for _, _, gc in queries for i in gc if para_is_bge[i])
    tot_bger = tot_gold - tot_bge

    print(
        f"\n================ {title} "
        f"({len(queries)} queries, {tot_gold} gold: BGE={tot_bge}, BGer={tot_bger}) ================"
    )

    # Precompute Stage-1 M5 BGE scores and Stage-2 1-hop BGer scores per query
    per_q_data = []
    for qid, law_weights, g_courts in queries:
        sw: dict[str, float] = {}
        for lk, w in law_weights:
            if lk not in sw or w > sw[lk]:
                sw[lk] = w

        bge_scores = score_m5_bge_pool(sw, idx, cit_counts, graph_2hop, bge_dec_to_pidxs, max_df=max_df)
        bge_ranked = sorted(bge_scores.items(), key=lambda kv: kv[1], reverse=True)

        # 1-hop BGer scores
        bger_1hop: dict[int, float] = defaultdict(float)
        for lk, w_law in sw.items():
            plist = postings.get(lk)
            if not plist or len(plist) > max_df:
                continue
            idf = math.log(1.0 + (n_paras + 1.0) / (len(plist) + 100.0))
            base = w_law * idf
            for pidx, tier in plist:
                if not para_is_bge[pidx]:
                    bger_1hop[pidx] += base * tier_w[tier]

        per_q_data.append((qid, sw, g_courts, bge_ranked, bger_1hop))

    # --- PART A: BGer-ONLY POOL ABLATION ---
    bger_configs = [
        ("M4-BGer: 1-hop + auth + drop0", {"use_rev": False, "drop0": True}),
        ("M6a-BGer: + rev(Top-40 BGE dec/cit, w=0.5)", {"use_rev": True, "top_bge": 40, "w_dec": 0.5, "w_cit": 1.5, "drop0": True, "require_1hop": False}),
        ("M6b-BGer: + rev(Top-60 BGE dec/cit, w=1.5)", {"use_rev": True, "top_bge": 60, "w_dec": 1.5, "w_cit": 4.0, "drop0": True, "require_1hop": False}),
        ("M6c-BGer: + rev(Top-80 BGE, gated by 1-hop)", {"use_rev": True, "top_bge": 80, "w_dec": 2.0, "w_cit": 6.0, "drop0": True, "require_1hop": True}),
        ("M6d-BGer: + rev(Top-80 BGE, mult boost)", {"use_rev": True, "top_bge": 80, "w_dec": 2.0, "w_cit": 6.0, "drop0": True, "mult_mode": True}),
        ("M6e-BGer: + rev(Top-80 BGE, keep0, mult)", {"use_rev": True, "top_bge": 80, "w_dec": 2.0, "w_cit": 6.0, "drop0": False, "mult_mode": True}),
    ]

    print(
        f"\n--- BGer-ONLY POOL ({tot_bger} gold BGer paras) ---\n"
        f"{'Method':46s} | {'R@100':>5s} | {'R@500':>5s} | {'R@1k':>5s} | "
        f"{'R@5k':>5s} | {'R@10k':>5s} | {'R@All':>5s} | {'MedRk':>6s}"
    )
    print("-" * 102)

    best_bger_ranked_per_q = None
    best_bger_r1k = -1.0

    for label, cfg in bger_configs:
        hits = {100: 0, 500: 0, 1000: 0, 5000: 0, 10000: 0, 99999999: 0}
        hit_ranks: list[int] = []
        ranked_per_q = []

        for _qid, _sw, g_courts, bge_ranked, bger_1hop in per_q_data:
            drop0 = cfg.get("drop0", True)
            # Base 1-hop score with authority
            scores: dict[int, float] = {}
            for pidx, s1 in bger_1hop.items():
                deg = para_in_deg[pidx]
                if drop0 and deg == 0:
                    continue
                scores[pidx] = s1 * (1.0 + 1.0 * math.log1p(deg))

            if cfg.get("use_rev", False) and bge_ranked:
                top_bge = cfg["top_bge"]
                w_dec = cfg["w_dec"]
                w_cit = cfg["w_cit"]
                req_1hop = cfg.get("require_1hop", False)
                mult_mode = cfg.get("mult_mode", False)

                # Normalize anchor BGE scores to [0, 1]
                max_b = bge_ranked[0][1] if bge_ranked[0][1] > 0 else 1.0
                anchor_decs: dict[str, float] = {}
                anchor_cits: list[tuple[str, float]] = []
                for bpidx, bscore in bge_ranked[:top_bge]:
                    bnorm = bscore / max_b
                    bcit = para_cits[bpidx]
                    bdec = normalize_source_decision_id(bcit)
                    if bdec not in anchor_decs or bnorm > anchor_decs[bdec]:
                        anchor_decs[bdec] = bnorm
                    anchor_cits.append((bcit, bnorm))

                rev_scores: dict[int, float] = defaultdict(float)
                for bdec, bnorm in anchor_decs.items():
                    arr = bge_dec_to_bger.get(bdec)
                    if not arr or len(arr) > 30_000:
                        continue
                    # Damp generic BGE hubs by IDF over BGer corpus
                    hub_idf = math.log(1.0 + n_paras / (len(arr) + 50.0)) / 10.0
                    contrib = w_dec * bnorm * hub_idf
                    for pidx in arr:
                        rev_scores[pidx] += contrib

                for bcit, bnorm in anchor_cits:
                    arr = bge_cit_to_bger.get(bcit)
                    if not arr or len(arr) > 15_000:
                        continue
                    hub_idf = math.log(1.0 + n_paras / (len(arr) + 20.0)) / 10.0
                    contrib = w_cit * bnorm * hub_idf
                    for pidx in arr:
                        rev_scores[pidx] += contrib

                # Combine 1-hop + reverse co-citation
                if mult_mode:
                    # Multiplicative boost on 1-hop + additive fallback for strong rev-only hits
                    for pidx, rs in rev_scores.items():
                        deg = para_in_deg[pidx]
                        if drop0 and deg == 0:
                            continue
                        auth = 1.0 + 1.0 * math.log1p(deg)
                        if pidx in scores:
                            scores[pidx] = scores[pidx] * (1.0 + 0.8 * rs) + 8.0 * rs * auth
                        else:
                            scores[pidx] = 6.0 * rs * auth
                else:
                    for pidx, rs in rev_scores.items():
                        if req_1hop and pidx not in scores:
                            continue
                        deg = para_in_deg[pidx]
                        if drop0 and deg == 0:
                            continue
                        auth = 1.0 + 1.0 * math.log1p(deg)
                        scores[pidx] = scores.get(pidx, 0.0) + 12.0 * rs * auth

            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            ranked_per_q.append(ranked)
            rank_map = {pidx: r + 1 for r, (pidx, _) in enumerate(ranked)}

            for gc in g_courts:
                if para_is_bge[gc]:
                    continue
                rk = rank_map.get(gc)
                if rk is not None:
                    hit_ranks.append(rk)
                    for k in hits:
                        if rk <= k:
                            hits[k] += 1

        med = sorted(hit_ranks)[len(hit_ranks) // 2] if hit_ranks else -1
        r1k = hits[1000] / tot_bger
        if r1k > best_bger_r1k:
            best_bger_r1k = r1k
            best_bger_ranked_per_q = ranked_per_q
        print(
            f"{label:46s} | "
            f"{hits[100]/tot_bger:5.1%} | "
            f"{hits[500]/tot_bger:5.1%} | "
            f"{hits[1000]/tot_bger:5.1%} | "
            f"{hits[5000]/tot_bger:5.1%} | "
            f"{hits[10000]/tot_bger:5.1%} | "
            f"{hits[99999999]/tot_bger:5.1%} | {med:6d}"
        )

    # --- PART B: QUOTA-BALANCED COMBINED POOL (M5 BGE + Best M6 BGer) ---
    if best_bger_ranked_per_q is not None:
        print(f"\n--- QUOTA-MERGED COMBINED POOL (M5 BGE + Best M6 BGer, {tot_gold} gold paras) ---")
        for bge_q, bger_q in [(500, 500), (1000, 1000), (2000, 3000), (3000, 7000)]:
            hit_all = hit_bge = hit_bger = 0
            for (_qid, _sw, g_courts, bge_ranked, _), bger_ranked in zip(per_q_data, best_bger_ranked_per_q):
                pool = {p for p, _ in bge_ranked[:bge_q]} | {p for p, _ in bger_ranked[:bger_q]}
                for gc in g_courts:
                    if gc in pool:
                        hit_all += 1
                        if para_is_bge[gc]:
                            hit_bge += 1
                        else:
                            hit_bger += 1
            tot_k = bge_q + bger_q
            print(
                f"  Pool={tot_k:5d} (BGE {bge_q:4d} + BGer {bger_q:4d}) | "
                f"All={hit_all:3d}/{tot_gold} ({hit_all/tot_gold:5.1%}) | "
                f"BGE={hit_bge:2d}/{tot_bge} ({hit_bge/tot_bge:5.1%}) | "
                f"BGer={hit_bger:2d}/{tot_bger} ({hit_bger/tot_bger:5.1%})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & evaluate Reverse BGE->BGer index (M6)")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    load_law_codes(Path("data/laws_de.csv"))
    cit_counts = load_citation_counts(Path("court_case_citations_v1.csv.gz"))
    idx = load_tiered_index(Path("court_paragraph_statutes_v1.csv.gz"), cit_counts)

    with Path("statute_bge_2hop_v1.pkl").open("rb") as f:
        graph_2hop = pickle.load(f)

    bge_dec_to_pidxs: dict[str, list[int]] = defaultdict(list)
    for pidx, (cit, is_b) in enumerate(zip(idx["para_cits"], idx["para_is_bge"])):
        if is_b:
            bge_dec_to_pidxs[normalize_source_decision_id(cit)].append(pidx)

    rev_path = Path("bge_to_bger_reverse_v1.pkl")
    if rev_path.exists() and not args.rebuild:
        print(f"Loading existing reverse index from {rev_path}...")
        with rev_path.open("rb") as f:
            rev_idx = pickle.load(f)
    else:
        rev_idx = build_reverse_index(
            Path("data/court_considerations.csv"),
            idx["cit_to_idx"],
            idx["para_is_bge"],
            rev_path,
        )

    cit_to_idx = idx["cit_to_idx"]

    # 1. ORACLE val.csv
    oracle_val = []
    with Path("data/val.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cits = [c.strip() for c in r["gold_citations"].split(";") if c.strip()]
            g_courts = [cit_to_idx[c] for c in cits if c in cit_to_idx]
            g_laws = [c for c in cits if c not in cit_to_idx]
            lws = [(f"{p[0]}|{p[1]}", 1.0) for l in g_laws if (p := parse_law_citation(l))]
            oracle_val.append((r["query_id"], lws, g_courts))
    run_bger_and_combined_eval("ORACLE val.csv", idx, cit_counts, graph_2hop, rev_idx, bge_dec_to_pidxs, oracle_val)

    # 2. REAL V3 Top-20 Pred Laws -> val.csv
    v3_path = Path("fusion_v3_candidates.json.gz")
    if v3_path.exists():
        with gzip.open(v3_path, "rt", encoding="utf-8") as f:
            v3 = json.load(f)
        val_v3 = []
        with Path("data/val.csv").open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                qid = r["query_id"]
                cits = [c.strip() for c in r["gold_citations"].split(";") if c.strip()]
                g_courts = [cit_to_idx[c] for c in cits if c in cit_to_idx]
                top_items = sorted(v3["val"][qid], key=lambda x: x["rerank_logit"], reverse=True)[:20]
                lws = []
                for it in top_items:
                    p = parse_law_citation(it["citation"])
                    if p:
                        lws.append((f"{p[0]}|{p[1]}", (0.25 + float(it["rerank_prob"])) ** 2))
                val_v3.append((qid, lws, g_courts))
        run_bger_and_combined_eval("REAL V3 Top-20 Pred Laws -> val.csv", idx, cit_counts, graph_2hop, rev_idx, bge_dec_to_pidxs, val_v3)


if __name__ == "__main__":
    main()
