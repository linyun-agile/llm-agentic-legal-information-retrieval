"""Build & evaluate 2-hop Statute -> Citing Case -> Cited BGE co-citation graph (M5).

Key insight:
1. ~25% of gold BGEs (e.g. pre-2011 `BGE 132 I 21` before federal StPO, or principle-only
   `BGE 131 III 209`) never mention the modern statute directly, so 1-hop statute->case
   lookup misses them completely.
2. However, modern decisions discussing `Art. 221 StPO` repeatedly cite `BGE 132 I 21 E. 3.2`
   (or `ATF 132 I 21 consid. 3.2`) in the EXACT SAME PARAGRAPH!
3. Extracting same-paragraph `(statute, cited_BGE)` AND `(statute, cited_BGE_consideration)`
   edges (excluding self-citations) and scoring by frequency * specificity:
       score(s, b) = log1p(co_count) * (co_count / (total_bge_in_deg + 15))
   suppresses generic procedural hubs (like `BGE 133 II 249`) while rocketing true
   statute-specific leading cases (`BGE 132 I 21 E. 3.2`) straight into the Top-100!

Outputs:
- `statute_bge_2hop_v1.pkl`: compact 2-hop co-citation graph (decision-level & para-level)
- Full ablation comparing M3, M4e, and M5 (1-hop + 2-hop) on:
  * ORACLE val.csv (overall, BGE, BGer)
  * ORACLE train.csv (BGE)
  * REAL V3 Top-20 Pred Laws -> val.csv (overall, BGE, BGer)
  * Separate BGE-only & BGer-only pool evaluation (fixing BGE crowding out BGer).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import pickle
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

csv.field_size_limit(sys.maxsize)

from build_court_statute_attribution import (
    extract_statute_pairs,
    load_law_codes,
    parse_law_citation,
)
from count_case_citations import normalize_source_decision_id
from eval_statute_citation_fusion import load_citation_counts, load_tiered_index

# Match BGE/ATF/DTF + optional consideration number (E. 3.2 / consid. 3.2 / cons. 3.2 / Erw. 3.2)
BGE_WITH_E_RE = re.compile(
    r"\b(?:BGE|ATF|DTF)\s+(\d{1,3})\s+([IVX]+[ab]?)\s+(\d{1,4})"
    r"(?:\s+(?:E\.|Erw\.|consid\.|cons\.|c\.)\s*(\d+(?:\.\d+)*[a-z]?))?"
)


def build_2hop_graph(
    court_csv: Path,
    known_codes: set[str],
    valid_bge_decs: set[str],
    valid_bge_cits: set[str],
    out_path: Path,
) -> dict[str, Any]:
    """Single streaming pass over court_considerations.csv to extract same-para (statute -> BGE) edges."""
    t0 = time.time()

    # Track per-source-decision unique (statute, bge_dec) and (statute, bge_cit) pairs
    # To keep RAM small, count at paragraph level directly (fast & low memory) and cap repeated
    # same-para duplicates automatically via set() per row.
    stat_to_bge_dec: dict[str, Counter[str]] = defaultdict(Counter)
    stat_to_bge_cit: dict[str, Counter[str]] = defaultdict(Counter)

    total_rows = 0
    rows_with_co = 0

    with court_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            total_rows += 1
            text = r["text"]
            # Fast pre-check: need both a BGE/ATF/DTF mention and a statute trigger
            if ("BGE" in text or "ATF" in text or "DTF" in text) and ("rt." in text or "rt " in text):
                statutes = extract_statute_pairs(text, known_codes)
                if statutes:
                    src_dec = normalize_source_decision_id(r["citation"])
                    bge_decs_found: set[str] = set()
                    bge_cits_found: set[str] = set()

                    for m in BGE_WITH_E_RE.finditer(text):
                        b_dec = f"BGE {m.group(1)} {m.group(2)} {m.group(3)}"
                        if b_dec == src_dec or b_dec not in valid_bge_decs:
                            continue
                        bge_decs_found.add(b_dec)
                        e_num = m.group(4)
                        if e_num:
                            b_cit = f"{b_dec} E. {e_num}"
                            if b_cit in valid_bge_cits:
                                bge_cits_found.add(b_cit)

                    if bge_decs_found:
                        rows_with_co += 1
                        for s in statutes:
                            cnt_d = stat_to_bge_dec[s]
                            for bd in bge_decs_found:
                                cnt_d[bd] += 1
                            if bge_cits_found:
                                cnt_c = stat_to_bge_cit[s]
                                for bc in bge_cits_found:
                                    cnt_c[bc] += 1

            if total_rows % 500_000 == 0:
                print(
                    f"  Scanned {total_rows:,} rows ({rows_with_co:,} co-citation paras) "
                    f"in {time.time() - t0:.1f}s",
                    flush=True,
                )

    # Prune tiny noise (co_count == 1 for huge lists? Keep all >= 1 for top-200 per statute to stay tiny)
    dec_edges: dict[str, list[tuple[str, int]]] = {}
    cit_edges: dict[str, list[tuple[str, int]]] = {}
    for s, cnt in stat_to_bge_dec.items():
        # Keep top 300 most co-cited BGEs per statute
        dec_edges[s] = cnt.most_common(300)
    for s, cnt in stat_to_bge_cit.items():
        cit_edges[s] = cnt.most_common(300)

    graph = {
        "dec_edges": dec_edges,
        "cit_edges": cit_edges,
        "rows_with_co": rows_with_co,
    }
    with out_path.open("wb") as f:
        pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Built 2-hop BGE graph in {time.time() - t0:.1f}s: "
        f"{len(dec_edges):,} statutes with BGE dec edges, "
        f"{len(cit_edges):,} statutes with exact BGE E. para edges. "
        f"Saved {out_path} ({size_mb:.1f} MB)"
    )
    return graph


def eval_m5(
    title: str,
    idx: dict,
    cit_counts: dict[str, int],
    graph: dict[str, Any],
    bge_dec_to_pidxs: dict[str, list[int]],
    queries: list[tuple[str, list[tuple[str, float]], list[int]]],
    configs: list[tuple[str, dict]],
) -> None:
    postings = idx["postings"]
    para_is_bge = idx["para_is_bge"]
    para_in_deg = idx["para_in_deg"]
    cit_to_idx = idx["cit_to_idx"]
    n_paras = len(idx["para_cits"])
    dec_edges = graph["dec_edges"]
    cit_edges = graph["cit_edges"]

    tot_gold = sum(len(gc) for _, _, gc in queries)
    tot_bge = sum(1 for _, _, gc in queries for i in gc if para_is_bge[i])
    tot_bger = tot_gold - tot_bge

    print(
        f"\n================ {title} "
        f"({len(queries)} queries, {tot_gold} gold: BGE={tot_bge}, BGer={tot_bger}) ================"
    )
    print(
        f"{'Method':44s} | {'R@100':>5s} | {'R@500':>5s} | {'R@1k':>5s} | "
        f"{'R@5k':>5s} | {'R@10k':>5s} | {'R@All':>5s} | {'BGE@1k':>6s} | {'BGEAll':>6s} | {'MedRk':>6s}"
    )
    print("-" * 124)

    for label, cfg in configs:
        tier_w = cfg["tier_w"]
        alpha_auth = cfg.get("alpha_auth", 0.5)
        drop_zero_bger = cfg.get("drop_zero_bger", True)
        w_2hop_dec = cfg.get("w_2hop_dec", 0.0)
        w_2hop_cit = cfg.get("w_2hop_cit", 0.0)
        max_df = cfg.get("max_df", 80_000)
        pool_mode = cfg.get("pool_mode", "mixed")  # "mixed", "bge_only", "bger_only"

        hits = {100: 0, 500: 0, 1000: 0, 5000: 0, 10000: 0, 99999999: 0}
        bge_1k = 0
        bge_all = 0
        hit_ranks: list[int] = []

        denom = tot_bge if pool_mode == "bge_only" else (tot_bger if pool_mode == "bger_only" else tot_gold)
        if denom == 0:
            continue

        for _qid, law_weights, g_courts in queries:
            sw: dict[str, float] = {}
            for lk, w in law_weights:
                if lk not in sw or w > sw[lk]:
                    sw[lk] = w

            scores: dict[int, float] = defaultdict(float)

            # 1-hop tiered statute attribution score
            for lk, w_law in sw.items():
                plist = postings.get(lk)
                if not plist:
                    continue
                df = len(plist)
                if df > max_df:
                    continue
                idf = math.log(1.0 + (n_paras + 1.0) / (df + 100.0))
                base = w_law * idf
                for pidx, tier in plist:
                    tw = tier_w[tier]
                    if tw > 0.0:
                        scores[pidx] += base * tw

            # Apply authority multiplier to 1-hop scores
            final_scores: dict[int, float] = {}
            for pidx, s in scores.items():
                is_b = para_is_bge[pidx]
                if pool_mode == "bge_only" and not is_b:
                    continue
                if pool_mode == "bger_only" and is_b:
                    continue
                deg = para_in_deg[pidx]
                if drop_zero_bger and (not is_b) and deg == 0:
                    continue
                mult = 1.0 + alpha_auth * math.log1p(deg)
                final_scores[pidx] = s * mult

            # 2-hop BGE co-citation score (decision-level + exact paragraph-level)
            if (w_2hop_dec > 0.0 or w_2hop_cit > 0.0) and pool_mode != "bger_only":
                for lk, w_law in sw.items():
                    plist = postings.get(lk)
                    df = len(plist) if plist else 100
                    if df > max_df:
                        continue
                    idf = math.log(1.0 + (n_paras + 1.0) / (df + 100.0))

                    if w_2hop_dec > 0.0 and lk in dec_edges:
                        for b_dec, co_cnt in dec_edges[lk]:
                            if co_cnt < 2:
                                continue
                            b_deg = cit_counts.get(b_dec, 1)
                            # Frequency * Specificity (suppresses generic procedural hubs)
                            spec = co_cnt / (b_deg + 15.0)
                            hop_score = w_2hop_dec * w_law * idf * math.log1p(co_cnt) * (0.3 + 2.5 * spec)
                            for pidx in bge_dec_to_pidxs.get(b_dec, ()):
                                final_scores[pidx] = final_scores.get(pidx, 0.0) + hop_score

                    if w_2hop_cit > 0.0 and lk in cit_edges:
                        for b_cit, co_cnt in cit_edges[lk]:
                            pidx = cit_to_idx.get(b_cit)
                            if pidx is None:
                                continue
                            b_dec = normalize_source_decision_id(b_cit)
                            b_deg = cit_counts.get(b_dec, 1)
                            spec = co_cnt / (b_deg + 10.0)
                            hop_score = w_2hop_cit * w_law * idf * math.log1p(co_cnt) * (0.5 + 3.0 * spec)
                            final_scores[pidx] = final_scores.get(pidx, 0.0) + hop_score

            ranked = sorted(final_scores.items(), key=lambda kv: kv[1], reverse=True)
            rank_map = {pidx: r + 1 for r, (pidx, _) in enumerate(ranked)}

            for gc in g_courts:
                is_b = para_is_bge[gc]
                if pool_mode == "bge_only" and not is_b:
                    continue
                if pool_mode == "bger_only" and is_b:
                    continue
                rk = rank_map.get(gc)
                if rk is not None:
                    hit_ranks.append(rk)
                    for k in hits:
                        if rk <= k:
                            hits[k] += 1
                    if is_b:
                        bge_all += 1
                        if rk <= 1000:
                            bge_1k += 1

        med = sorted(hit_ranks)[len(hit_ranks) // 2] if hit_ranks else -1
        bge1k_str = f"{bge_1k/tot_bge:6.1%}" if (tot_bge and pool_mode != "bger_only") else "   n/a"
        bgeall_str = f"{bge_all/tot_bge:6.1%}" if (tot_bge and pool_mode != "bger_only") else "   n/a"
        print(
            f"{label:44s} | "
            f"{hits[100]/denom:5.1%} | "
            f"{hits[500]/denom:5.1%} | "
            f"{hits[1000]/denom:5.1%} | "
            f"{hits[5000]/denom:5.1%} | "
            f"{hits[10000]/denom:5.1%} | "
            f"{hits[99999999]/denom:5.1%} | "
            f"{bge1k_str} | {bgeall_str} | {med:6d}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & evaluate 2-hop BGE co-citation (M5)")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    _, known_codes = load_law_codes(Path("data/laws_de.csv"))
    cit_counts = load_citation_counts(Path("court_case_citations_v1.csv.gz"))
    idx = load_tiered_index(Path("court_paragraph_statutes_v1.csv.gz"), cit_counts)

    # Map BGE decision_id -> list of substantive para indices
    bge_dec_to_pidxs: dict[str, list[int]] = defaultdict(list)
    valid_bge_cits: set[str] = set()
    for pidx, (cit, is_b) in enumerate(zip(idx["para_cits"], idx["para_is_bge"])):
        if is_b:
            valid_bge_cits.add(cit)
            bge_dec_to_pidxs[normalize_source_decision_id(cit)].append(pidx)
    valid_bge_decs = set(bge_dec_to_pidxs.keys())

    graph_path = Path("statute_bge_2hop_v1.pkl")
    if graph_path.exists() and not args.rebuild:
        print(f"Loading existing 2-hop graph from {graph_path}...")
        with graph_path.open("rb") as f:
            graph = pickle.load(f)
    else:
        graph = build_2hop_graph(
            Path("data/court_considerations.csv"),
            known_codes,
            valid_bge_decs,
            valid_bge_cits,
            graph_path,
        )

    # Spot check: top 2-hop BGEs for 221|StPO (val_001) and 273|ZGB (val_005)
    for test_stat in ("221|StPO", "273|ZGB", "17|IVG"):
        top_c = graph["cit_edges"].get(test_stat, [])[:8]
        print(f"  2-hop top exact BGE E. for {test_stat}: {top_c}")

    configs = [
        (
            "M4e: 1-hop 3-Tier + auth + drop0BGer",
            {"tier_w": {1: 1.0, 2: 0.65, 3: 0.30}, "alpha_auth": 1.0, "drop_zero_bger": True},
        ),
        (
            "M5a: M4e + 2-hop BGE dec (w=2.0)",
            {"tier_w": {1: 1.0, 2: 0.65, 3: 0.30}, "alpha_auth": 1.0, "drop_zero_bger": True, "w_2hop_dec": 2.0},
        ),
        (
            "M5b: M4e + 2-hop BGE dec+para (2.0/6.0)",
            {"tier_w": {1: 1.0, 2: 0.65, 3: 0.30}, "alpha_auth": 1.0, "drop_zero_bger": True, "w_2hop_dec": 2.0, "w_2hop_cit": 6.0},
        ),
        (
            "M5c: M4e + 2-hop BGE dec+para (4.0/12.0)",
            {"tier_w": {1: 1.0, 2: 0.65, 3: 0.30}, "alpha_auth": 1.0, "drop_zero_bger": True, "w_2hop_dec": 4.0, "w_2hop_cit": 12.0},
        ),
        (
            "M5-BGE-POOL ONLY (dec+para 4.0/12.0)",
            {"tier_w": {1: 1.0, 2: 0.65, 3: 0.30}, "alpha_auth": 1.0, "w_2hop_dec": 4.0, "w_2hop_cit": 12.0, "pool_mode": "bge_only"},
        ),
        (
            "M4-BGer-POOL ONLY (1-hop + auth + drop0)",
            {"tier_w": {1: 1.0, 2: 0.65, 3: 0.30}, "alpha_auth": 1.0, "drop_zero_bger": True, "pool_mode": "bger_only"},
        ),
    ]

    cit_to_idx = idx["cit_to_idx"]
    for split_name, path in [("ORACLE val.csv", Path("data/val.csv")), ("ORACLE train.csv", Path("data/train.csv"))]:
        queries = []
        with path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cits = [c.strip() for c in r["gold_citations"].split(";") if c.strip()]
                g_courts = [cit_to_idx[c] for c in cits if c in cit_to_idx]
                g_laws = [c for c in cits if c not in cit_to_idx]
                if not g_courts:
                    continue
                lws = [(f"{p[0]}|{p[1]}", 1.0) for l in g_laws if (p := parse_law_citation(l))]
                if not lws:
                    continue
                queries.append((r["query_id"], lws, g_courts))
        eval_m5(split_name, idx, cit_counts, graph, bge_dec_to_pidxs, queries, configs)

    # Real V3 Top-20 Pred Laws on val.csv
    v3_path = Path("fusion_v3_candidates.json.gz")
    if v3_path.exists():
        with gzip.open(v3_path, "rt", encoding="utf-8") as f:
            v3 = json.load(f)
        val_v3_queries = []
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
                val_v3_queries.append((qid, lws, g_courts))
        eval_m5("REAL V3 Top-20 Pred Laws -> val.csv", idx, cit_counts, graph, bge_dec_to_pidxs, val_v3_queries, configs)


if __name__ == "__main__":
    main()
