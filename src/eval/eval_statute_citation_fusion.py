"""Ablation: 3-Tier Statute Attribution (M3) vs + Citation Authority Prior (M4).

Reads:
- `court_paragraph_statutes_v1.csv.gz` (2.09M substantive paragraphs, 3-tier statute labels)
- `court_case_citations_v1.csv.gz` (normalized non-self citing_decisions per case)
- `data/val.csv`, `data/train.csv`, and `fusion_v3_candidates.json.gz`

Evaluates both:
1. Oracle Gold Laws -> Court Paragraphs (`val.csv` + `train.csv`)
2. Real V3 Predicted Laws -> Court Paragraphs (`val.csv`)
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(sys.maxsize)

from build_court_statute_attribution import load_law_codes, parse_law_citation
from count_case_citations import normalize_source_decision_id


def load_citation_counts(path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            counts[r["decision_id"]] = int(r["citing_decisions"])
    return counts


def load_tiered_index(
    attr_path: Path,
    cit_counts: dict[str, int],
) -> dict:
    t0 = time.time()
    para_cits: list[str] = []
    para_is_bge = bytearray()
    para_in_deg: list[int] = []
    # statute -> list of (para_idx, tier)
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

    with gzip.open(attr_path, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pidx = len(para_cits)
            cit = r["citation"]
            para_cits.append(cit)
            para_is_bge.append(1 if r["is_bge"] == "1" else 0)
            norm_dec = normalize_source_decision_id(cit)
            para_in_deg.append(cit_counts.get(norm_dec, 0))

            for tier, col in ((1, "direct_statutes"), (2, "section_statutes"), (3, "decision_statutes")):
                val = r[col]
                if val:
                    for s in val.split(";"):
                        postings[s].append((pidx, tier))

    print(
        f"Loaded {len(para_cits):,} substantive paragraphs & {len(postings):,} statute keys "
        f"in {time.time() - t0:.1f}s"
    )
    return {
        "para_cits": para_cits,
        "para_is_bge": para_is_bge,
        "para_in_deg": para_in_deg,
        "postings": postings,
        "cit_to_idx": {c: i for i, c in enumerate(para_cits)},
    }


def run_eval(
    title: str,
    idx: dict,
    queries: list[tuple[str, list[tuple[str, float]], list[int]]],
    configs: list[tuple[str, dict]],
) -> None:
    postings = idx["postings"]
    para_is_bge = idx["para_is_bge"]
    para_in_deg = idx["para_in_deg"]
    n_paras = len(idx["para_cits"])

    tot_gold = sum(len(gc) for _, _, gc in queries)
    tot_bge = sum(1 for _, _, gc in queries for i in gc if para_is_bge[i])
    tot_bger = tot_gold - tot_bge

    print(
        f"\n================ {title} "
        f"({len(queries)} queries, {tot_gold} gold: BGE={tot_bge}, BGer={tot_bger}) ================"
    )
    print(
        f"{'Method':44s} | {'R@100':>5s} | {'R@500':>5s} | {'R@1k':>5s} | "
        f"{'R@5k':>5s} | {'R@10k':>5s} | {'R@All':>5s} | {'BGE@1k':>6s} | {'BGer@1k':>7s} | {'MedRk':>6s}"
    )
    print("-" * 124)

    for label, cfg in configs:
        tier_w = cfg["tier_w"]
        alpha_auth = cfg.get("alpha_auth", 0.0)
        bge_mult = cfg.get("bge_mult", 1.15)
        drop_zero_bger = cfg.get("drop_zero_bger", False)
        max_df = cfg.get("max_df", 80_000)

        hits = {100: 0, 500: 0, 1000: 0, 5000: 0, 10000: 0, 99999999: 0}
        bge_1k = 0
        bger_1k = 0
        hit_ranks: list[int] = []

        for _qid, law_weights, g_courts in queries:
            # Deduplicate statute keys keeping max weight
            sw: dict[str, float] = {}
            for lk, w in law_weights:
                if lk not in sw or w > sw[lk]:
                    sw[lk] = w

            scores: dict[int, float] = defaultdict(float)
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

            # Apply authority prior & optional zero-cited BGer pruning
            scored_list: list[tuple[int, float]] = []
            for pidx, s in scores.items():
                is_b = para_is_bge[pidx]
                deg = para_in_deg[pidx]
                if drop_zero_bger and (not is_b) and deg == 0:
                    continue
                mult = bge_mult if is_b else 1.0
                if alpha_auth > 0.0:
                    # Smooth log-authority multiplier: 1 + alpha * log1p(citing_decisions)
                    mult *= 1.0 + alpha_auth * math.log1p(deg)
                scored_list.append((pidx, s * mult))

            scored_list.sort(key=lambda kv: kv[1], reverse=True)
            rank_map = {pidx: r + 1 for r, (pidx, _) in enumerate(scored_list)}

            for gc in g_courts:
                rk = rank_map.get(gc)
                if rk is not None:
                    hit_ranks.append(rk)
                    for k in hits:
                        if rk <= k:
                            hits[k] += 1
                    if rk <= 1000:
                        if para_is_bge[gc]:
                            bge_1k += 1
                        else:
                            bger_1k += 1

        med = sorted(hit_ranks)[len(hit_ranks) // 2] if hit_ranks else -1
        bge_str = f"{bge_1k/tot_bge:6.1%}" if tot_bge else "   n/a"
        bger_str = f"{bger_1k/tot_bger:7.1%}" if tot_bger else "    n/a"
        print(
            f"{label:44s} | "
            f"{hits[100]/tot_gold:5.1%} | "
            f"{hits[500]/tot_gold:5.1%} | "
            f"{hits[1000]/tot_gold:5.1%} | "
            f"{hits[5000]/tot_gold:5.1%} | "
            f"{hits[10000]/tot_gold:5.1%} | "
            f"{hits[99999999]/tot_gold:5.1%} | "
            f"{bge_str} | {bger_str} | {med:6d}"
        )


def main() -> None:
    load_law_codes(Path("data/laws_de.csv"))
    cit_counts = load_citation_counts(Path("court_case_citations_v1.csv.gz"))
    idx = load_tiered_index(Path("court_paragraph_statutes_v1.csv.gz"), cit_counts)
    cit_to_idx = idx["cit_to_idx"]

    configs = [
        (
            "M3: 3-Tier only (baseline)",
            {"tier_w": {1: 1.0, 2: 0.65, 3: 0.30}, "alpha_auth": 0.0, "bge_mult": 1.15},
        ),
        (
            "M4a: M3 + drop 0-cited BGer",
            {"tier_w": {1: 1.0, 2: 0.65, 3: 0.30}, "alpha_auth": 0.0, "bge_mult": 1.15, "drop_zero_bger": True},
        ),
        (
            "M4b: M3 + log1p(auth) a=0.25",
            {"tier_w": {1: 1.0, 2: 0.65, 3: 0.30}, "alpha_auth": 0.25, "bge_mult": 1.0},
        ),
        (
            "M4c: M3 + log1p(auth) a=0.50",
            {"tier_w": {1: 1.0, 2: 0.65, 3: 0.30}, "alpha_auth": 0.50, "bge_mult": 1.0},
        ),
        (
            "M4d: M3 + log1p(auth) a=0.50 + drop0BGer",
            {"tier_w": {1: 1.0, 2: 0.65, 3: 0.30}, "alpha_auth": 0.50, "bge_mult": 1.0, "drop_zero_bger": True},
        ),
        (
            "M4e: M3 + log1p(auth) a=1.00 + drop0BGer",
            {"tier_w": {1: 1.0, 2: 0.65, 3: 0.30}, "alpha_auth": 1.00, "bge_mult": 1.0, "drop_zero_bger": True},
        ),
    ]

    # 1. Oracle eval on val.csv and train.csv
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
        run_eval(split_name, idx, queries, configs)

    # 2. Real V3 Predicted Laws on val.csv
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
        run_eval("REAL V3 Top-20 Pred Laws -> val.csv", idx, val_v3_queries, configs)


if __name__ == "__main__":
    main()
