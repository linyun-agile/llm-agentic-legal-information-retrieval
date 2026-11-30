"""Evaluate narrative-matched decision -> statute extraction locally.

Reads:
- `narrative_top100_decisions.json.gz` (from `run_narrative_bge_on_colab.py`)
- `court_paragraph_statutes_v1.csv.gz` (3-tier normalized statutes per decision)
- `data/laws_de.csv` (mapping `art|CANON_CODE` -> exact law citations)
- `data/val.csv`, `data/train.csv`
- `fusion_v3_candidates.json.gz` (for complementarity analysis on `val.csv`)

Evaluates:
1. Article-level (`art|CODE`) Recall@10/20/50/100 on both `val.csv` (N=10) and `train.csv` (N=1,139)
   across Dense vs Hybrid, Top-M decisions (5/10/20/50/100), and weighting schemes (freq vs TF-IDF vs sharp TF-IDF).
2. Exact-citation expansion into `laws_de.csv` and complementarity with V3 (`fusion_v3_candidates.json.gz`).
3. Per-query case study on `val_001`..`val_010` (Top-3 matched decisions, newly recovered gold laws).
4. Bonus check: direct gold court decision hit rate inside Top-M narrative-matched decisions.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from build_court_statute_attribution import parse_court_citation, parse_law_citation
from eval_metrics import parse_citations

csv.field_size_limit(sys.maxsize)


def load_laws_mapping(laws_csv: Path) -> tuple[set[str], dict[str, list[str]], dict[str, str]]:
    """Return (law_cit_set, art_code_to_cits, cit_to_art_code)."""
    law_cits: set[str] = set()
    art_to_cits: dict[str, list[str]] = defaultdict(list)
    cit_to_art: dict[str, str] = {}
    with laws_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cit = r["citation"].strip()
            law_cits.add(cit)
            parsed = parse_law_citation(cit)
            if parsed is not None:
                key = f"{parsed[0]}|{parsed[1]}"
                art_to_cits[key].append(cit)
                cit_to_art[cit] = key
    return law_cits, art_to_cits, cit_to_art


def load_decision_statute_profiles(
    statutes_gz: Path,
) -> tuple[dict[str, Counter[str]], dict[str, float], int]:
    """Load per-decision statute counts (direct mentions weighted higher than decision-only) and IDF."""
    t0 = time.time()
    dec_direct_tf: dict[str, Counter[str]] = defaultdict(Counter)
    dec_all_sets: dict[str, set[str]] = {}

    with gzip.open(statutes_gz, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            dec_id = r["decision_id"]
            d_str = r["direct_statutes"]
            if d_str:
                c = dec_direct_tf[dec_id]
                for s in d_str.split(";"):
                    c[s] += 1
            if dec_id not in dec_all_sets:
                all_s: set[str] = set()
                for col in ("direct_statutes", "section_statutes", "decision_statutes"):
                    v = r[col]
                    if v:
                        all_s.update(v.split(";"))
                dec_all_sets[dec_id] = all_s

    # Ensure every decision's non-direct statutes (e.g. from narrative E. A/B/C) still get tf=1
    df: Counter[str] = Counter()
    for dec_id, all_s in dec_all_sets.items():
        c = dec_direct_tf[dec_id]
        for s in all_s:
            df[s] += 1
            if s not in c:
                c[s] = 1

    n_docs = len(dec_all_sets)
    idf = {s: math.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0 for s, cnt in df.items()}
    print(
        f"Loaded statute profiles for {n_docs:,} decisions ({len(df):,} unique art|CODE) "
        f"in {time.time() - t0:.1f}s"
    )
    return dec_direct_tf, idf, n_docs


def load_gold_split(
    csv_path: Path,
    law_cits: set[str],
    cit_to_art: dict[str, str],
) -> dict[str, dict[str, set[str]]]:
    out: dict[str, dict[str, set[str]]] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            qid = r["query_id"]
            cits = set(parse_citations(r.get("gold_citations", "")))
            g_laws = cits & law_cits
            g_arts = {cit_to_art[c] for c in g_laws if c in cit_to_art}
            g_court_decs = set()
            for c in cits - law_cits:
                if " E. " in c:
                    dec_id, _, _, _ = parse_court_citation(c)
                    g_court_decs.add(dec_id)
            out[qid] = {
                "all": cits,
                "laws": g_laws,
                "arts": g_arts,
                "court_decs": g_court_decs,
            }
    return out


def score_statutes_for_query(
    matched_decs: list[list[Any]],
    dec_tf: dict[str, Counter[str]],
    idf: dict[str, float],
    top_m: int,
    mode: str,
    score_idx: int = 1,
) -> list[tuple[str, float]]:
    """Aggregate candidate `art|CODE` statutes from Top-M matched decisions.

    Modes:
    - `freq`        : sum(sim * (1 + log(tf)))
    - `tfidf`       : sum(sim * (1 + log(tf)) * idf)
    - `tfidf_sharp` : sum(softmax(sim / 0.05) * (1 + log(tf)) * idf)
    - `tfidf_rank`  : sum((1 / (rank + 5)) * (1 + log(tf)) * idf)
    """
    sliced = matched_decs[:top_m]
    if not sliced:
        return []

    sims = np.array([float(x[score_idx]) for x in sliced], dtype=np.float64)
    if mode == "tfidf_sharp":
        shifted = (sims - sims.max()) / 0.05
        weights = np.exp(np.clip(shifted, -50.0, 0.0))
        weights /= weights.sum() + 1e-12
    elif mode == "tfidf_rank":
        weights = np.array([1.0 / (r + 5.0) for r in range(len(sliced))], dtype=np.float64)
    else:
        weights = np.maximum(sims, 0.0)

    stat_scores: dict[str, float] = defaultdict(float)
    use_idf = mode != "freq"
    for idx, item in enumerate(sliced):
        dec_id = item[0]
        tf_map = dec_tf.get(dec_id)
        if not tf_map:
            continue
        w = float(weights[idx])
        if w <= 0.0:
            continue
        for s, cnt in tf_map.items():
            val = w * (1.0 + math.log(cnt))
            if use_idf:
                val *= idf.get(s, 1.0)
            stat_scores[s] += val

    return sorted(stat_scores.items(), key=lambda kv: -kv[1])


def eval_article_recall(
    split_res: dict[str, dict[str, list[list[Any]]]],
    gold_map: dict[str, dict[str, set[str]]],
    dec_tf: dict[str, Counter[str]],
    idf: dict[str, float],
    list_key: str,
    top_m: int,
    mode: str,
) -> dict[str, float]:
    ks = (5, 10, 20, 50, 100)
    recalls = {k: [] for k in ks}
    r_all: list[float] = []
    n_cands: list[int] = []

    for qid, g in gold_map.items():
        g_arts = g["arts"]
        if not g_arts or qid not in split_res:
            continue
        ranked = score_statutes_for_query(
            split_res[qid][list_key], dec_tf, idf, top_m=top_m, mode=mode
        )
        ranked_arts = [a for a, _ in ranked]
        n_cands.append(len(ranked_arts))
        for k in ks:
            recalls[k].append(len(set(ranked_arts[:k]) & g_arts) / len(g_arts))
        r_all.append(len(set(ranked_arts) & g_arts) / len(g_arts))

    return {
        **{f"R@{k}": float(np.mean(recalls[k])) for k in ks},
        "R@all": float(np.mean(r_all)),
        "avg_arts": float(np.mean(n_cands)),
        "n_q": len(r_all),
    }


def eval_v3_complementarity(
    val_res: dict[str, dict[str, list[list[Any]]]],
    val_gold: dict[str, dict[str, set[str]]],
    v3_path: Path,
    dec_tf: dict[str, Counter[str]],
    idf: dict[str, float],
    art_to_cits: dict[str, list[str]],
    list_key: str,
    top_m: int,
    mode: str,
) -> None:
    if not v3_path.exists():
        print(f"Skipping V3 complementarity ({v3_path} not found).")
        return

    v3_data = json.load(gzip.open(v3_path, "rt", encoding="utf-8"))["val"]

    print(
        f"\n=== V3 Complementarity on val.csv (list={list_key}, M={top_m}, mode={mode}) ==="
    )
    v3_recalls = []
    v3_sizes = []
    for qid, g in val_gold.items():
        if not g["laws"]:
            continue
        v3_set = {c["citation"] for c in v3_data.get(qid, [])}
        v3_recalls.append(len(v3_set & g["laws"]) / len(g["laws"]))
        v3_sizes.append(len(v3_set))
    print(
        f"  V3 Baseline Only: LawOnly Recall = {np.mean(v3_recalls):.4f} "
        f"(avg pool = {np.mean(v3_sizes):.1f})"
    )

    for top_k_arts in (10, 20, 30, 50, 100):
        narr_recalls = []
        union_recalls = []
        narr_sizes = []
        added_sizes = []
        new_hits_total = 0

        for qid, g in val_gold.items():
            g_laws = g["laws"]
            if not g_laws or qid not in val_res:
                continue
            ranked = score_statutes_for_query(
                val_res[qid][list_key], dec_tf, idf, top_m=top_m, mode=mode
            )
            expanded: set[str] = set()
            for art_code, _ in ranked[:top_k_arts]:
                expanded.update(art_to_cits.get(art_code, ()))

            v3_set = {c["citation"] for c in v3_data.get(qid, [])}
            union_set = v3_set | expanded
            narr_recalls.append(len(expanded & g_laws) / len(g_laws))
            union_recalls.append(len(union_set & g_laws) / len(g_laws))
            narr_sizes.append(len(expanded))
            added_sizes.append(len(expanded - v3_set))
            new_hits_total += len((expanded - v3_set) & g_laws)

        print(
            f"  Top-{top_k_arts:3d} arts -> NarrOnly R={np.mean(narr_recalls):.4f} "
            f"(avg {np.mean(narr_sizes):5.1f} cits) | "
            f"V3 U Narr R={np.mean(union_recalls):.4f} "
            f"(+{new_hits_total} new gold laws, +{np.mean(added_sizes):5.1f} avg cits)"
        )

    # Per-query case study for Top-30 arts
    print(f"\n=== Per-Query Case Study on val.csv (Top-30 arts, M={top_m}, {mode}) ===")
    for qid in sorted(val_gold.keys()):
        g = val_gold[qid]
        g_laws = g["laws"]
        g_arts = g["arts"]
        if qid not in val_res:
            continue
        top_decs = val_res[qid][list_key][:3]
        dec_str = ", ".join(f"{d[0]} ({d[1]:.3f}, {d[-1]})" for d in top_decs)
        ranked = score_statutes_for_query(
            val_res[qid][list_key], dec_tf, idf, top_m=top_m, mode=mode
        )
        top30_arts = [a for a, _ in ranked[:30]]
        expanded = set()
        for a in top30_arts:
            expanded.update(art_to_cits.get(a, ()))
        v3_set = {c["citation"] for c in v3_data.get(qid, [])}
        new_gold = sorted((expanded - v3_set) & g_laws)
        hit_arts = sorted(set(top30_arts) & g_arts)
        print(f"\n[{qid}] Gold arts ({len(g_arts)}): {sorted(g_arts)}")
        print(f"  Top-3 matched decisions : {dec_str}")
        print(f"  Top-10 extracted arts   : {[a for a, _ in ranked[:10]]}")
        print(f"  Hit gold arts in Top-30 : {hit_arts} ({len(hit_arts)}/{len(g_arts)})")
        print(f"  NEW gold laws vs V3     : {new_gold}")


def eval_court_decision_bonus(
    split_res: dict[str, dict[str, list[list[Any]]]],
    gold_map: dict[str, dict[str, set[str]]],
    split_name: str,
    list_key: str,
) -> None:
    ks = (10, 20, 50, 100)
    hits = {k: 0 for k in ks}
    total_gold_decs = 0
    for qid, g in gold_map.items():
        g_decs = g["court_decs"]
        if not g_decs or qid not in split_res:
            continue
        total_gold_decs += len(g_decs)
        ranked_decs = [x[0] for x in split_res[qid][list_key]]
        for k in ks:
            hits[k] += len(set(ranked_decs[:k]) & g_decs)
    if total_gold_decs > 0:
        parts = [f"@{k}={hits[k]}/{total_gold_decs} ({100.0*hits[k]/total_gold_decs:.1f}%)" for k in ks]
        print(f"  [Bonus] {split_name} gold court decision hits ({list_key}): " + " | ".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate narrative -> statute extraction locally")
    parser.add_argument(
        "--top100-gz", type=Path, default=Path("narrative_top100_decisions.json.gz")
    )
    parser.add_argument(
        "--statutes-gz", type=Path, default=Path("court_paragraph_statutes_v1.csv.gz")
    )
    parser.add_argument("--laws-csv", type=Path, default=Path("data/laws_de.csv"))
    parser.add_argument("--val-csv", type=Path, default=Path("data/val.csv"))
    parser.add_argument("--train-csv", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--v3-gz", type=Path, default=Path("fusion_v3_candidates.json.gz"))
    parser.add_argument("--export-candidates", type=Path, default=None)
    args = parser.parse_args()

    if not args.top100_gz.exists():
        raise FileNotFoundError(
            f"Missing {args.top100_gz}. Run `run_narrative_bge_on_colab.py` on Colab and "
            "download `narrative_top100_decisions.json.gz` to the workspace first."
        )

    law_cits, art_to_cits, cit_to_art = load_laws_mapping(args.laws_csv)
    dec_tf, idf, _ = load_decision_statute_profiles(args.statutes_gz)
    val_gold = load_gold_split(args.val_csv, law_cits, cit_to_art)
    train_gold = load_gold_split(args.train_csv, law_cits, cit_to_art)

    data = json.load(gzip.open(args.top100_gz, "rt", encoding="utf-8"))
    print(f"Loaded {args.top100_gz}: meta={data.get('meta')}")

    # 1. Ablation table on val and train
    for split_name, split_res, gold_map in (
        ("val.csv", data.get("val", {}), val_gold),
        ("train.csv", data.get("train", {}), train_gold),
    ):
        if not split_res:
            continue
        print(f"\n================ {split_name} Article-Level Recall Ablation ================")
        print(
            f"{'List':13s} | {'M':>3s} | {'Mode':11s} | {'R@5':>6s} | {'R@10':>6s} | "
            f"{'R@20':>6s} | {'R@50':>6s} | {'R@100':>6s} | {'R@all':>6s} | {'AvgArts':>7s}"
        )
        print("-" * 98)

        best_cfg = ("hybrid_top100", 20, "tfidf")
        best_r20 = -1.0

        for list_key in ("dense_top100", "hybrid_top100"):
            for top_m in (5, 10, 20, 50, 100):
                for mode in ("freq", "tfidf", "tfidf_sharp"):
                    m = eval_article_recall(
                        split_res, gold_map, dec_tf, idf, list_key, top_m, mode
                    )
                    print(
                        f"{list_key:13s} | {top_m:3d} | {mode:11s} | "
                        f"{m['R@5']:6.4f} | {m['R@10']:6.4f} | {m['R@20']:6.4f} | "
                        f"{m['R@50']:6.4f} | {m['R@100']:6.4f} | {m['R@all']:6.4f} | "
                        f"{m['avg_arts']:7.1f}"
                    )
                    if m["R@20"] > best_r20:
                        best_r20 = m["R@20"]
                        best_cfg = (list_key, top_m, mode)

        print(f"\nBest {split_name} config by Article R@20: {best_cfg} (R@20={best_r20:.4f})")
        eval_court_decision_bonus(split_res, gold_map, split_name, best_cfg[0])

        if split_name == "val.csv":
            eval_v3_complementarity(
                split_res,
                gold_map,
                args.v3_gz,
                dec_tf,
                idf,
                art_to_cits,
                list_key=best_cfg[0],
                top_m=best_cfg[1],
                mode=best_cfg[2],
            )

    # Optional export of extracted statute candidates for downstream fusion
    if args.export_candidates is not None:
        out_cands: dict[str, dict[str, list[list[Any]]]] = {"val": {}, "test": {}, "train": {}}
        for sp_name in ("val", "test", "train"):
            for qid, qd in data.get(sp_name, {}).items():
                ranked = score_statutes_for_query(
                    qd["hybrid_top100"], dec_tf, idf, top_m=20, mode="tfidf"
                )
                out_cands[sp_name][qid] = [[a, round(sc, 6)] for a, sc in ranked[:100]]
        with gzip.open(args.export_candidates, "wt", encoding="utf-8") as gz:
            json.dump(out_cands, gz)
        print(f"\nExported extracted statute candidates to {args.export_candidates}")


if __name__ == "__main__":
    main()
