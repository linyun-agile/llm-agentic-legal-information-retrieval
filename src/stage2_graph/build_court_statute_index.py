"""Build a Decision-level Cross-Lingual Statute -> Court Considerations Inverted Index.

Scans `data/court_considerations.csv` (2.47M rows) once to:
1. Extract statute citations `(art_num, canon_code)` from each consideration text,
   normalizing DE / FR / IT / legacy Swiss federal code abbreviations (e.g. CPP->StPO,
   CC->ZGB, CO->OR, LAI->IVG, LTF/OJ->BGG).
2. Aggregate citations at the Decision level (e.g. `BGE 137 IV 122`, `1B_210/2023`)
   so that all considerations (`E. x.x`) of a decision inherit its statute citations.
3. Save a compact reusable index (`court_statute_index.pkl`) for fast downstream
   candidate compression.
4. Benchmark compression ratio and Court Recall (overall, BGE, and BGer) on `val.csv`
   using both real V3 predicted laws (`fusion_v3_candidates.json.gz`) and gold laws,
   plus report candidate pool sizes on `test.csv`.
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
from array import array
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

csv.field_size_limit(sys.maxsize)

# Canonical German code -> multilingual (DE/FR/IT) & legacy abbreviations
CANON_TO_ALIASES: dict[str, list[str]] = {
    "StPO": ["StPO", "CPP", "aStPO"],
    "StGB": ["StGB", "CP", "aStGB"],
    "ZGB": ["ZGB", "CC", "aZGB", "aCC"],
    "OR": ["OR", "CO", "aOR", "aCO"],
    "ZPO": ["ZPO", "CPC"],
    "BGG": ["BGG", "LTF", "OJ", "OG"],
    "SchKG": ["SchKG", "LP", "LEF"],
    "ATSG": ["ATSG", "LPGA"],
    "IVG": ["IVG", "LAI"],
    "UVG": ["UVG", "LAA", "LAINF"],
    "BV": ["BV", "Cst", "Cost", "aBV"],
    "StBOG": ["StBOG", "LOAP"],
    "IPRG": ["IPRG", "LDIP"],
    "ELG": ["ELG", "LPC"],
    "AHVG": ["AHVG", "LAVS"],
    "KVG": ["KVG", "LAMal"],
    "AVIG": ["AVIG", "LACI"],
    "USG": ["USG", "LPE"],
    "VwVG": ["VwVG", "PA"],
    "DBG": ["DBG", "LIFD"],
    "StHG": ["StHG", "LHID"],
    "AIG": ["AIG", "LEI", "AuG", "LEtr", "ANAG", "LSEE"],
    "AsylG": ["AsylG", "LAsi"],
    "SVG": ["SVG", "LCR"],
    "BetmG": ["BetmG", "LStup"],
    "UWG": ["UWG", "LCD"],
    "KG": ["KG", "LCart"],
    "URG": ["URG", "LDA"],
    "MSchG": ["MSchG", "LPM"],
    "PatG": ["PatG", "LBI"],
    "DSG": ["DSG", "LPD"],
    "BankG": ["BankG", "LB"],
    "GwG": ["GwG", "LBA"],
    "BEHG": ["BEHG", "LBVM"],
    "FinfraG": ["FinfraG", "LIMF"],
    "FIDLEG": ["FIDLEG", "LSFin"],
    "FINMAG": ["FINMAG", "LFINMA"],
    "VVG": ["VVG", "LCA"],
    "BVG": ["BVG", "LPP"],
    "RPG": ["RPG", "LAT"],
    "GSchG": ["GSchG", "LEaux"],
    "WaG": ["WaG", "LFo"],
    "NHG": ["NHG", "LPN"],
    "MWSTG": ["MWSTG", "LTVA"],
    "VStG": ["VStG", "LIA"],
    "FusG": ["FusG", "LFus"],
    "PartG": ["PartG", "LPart"],
    "BüG": ["BüG", "LN"],
    "LugÜ": ["LugÜ", "CL"],
    "EMRK": ["EMRK", "CEDH"],
    "GG": ["GG"],
    "MVG": ["MVG", "LAM"],
    "EO": ["EO", "LAPG"],
    "EOG": ["EOG", "LAPG"],
    "FamZG": ["FamZG", "LAFam"],
    "ArG": ["ArG", "LTr"],
    "GlG": ["GlG", "LEg"],
    "BEG": ["BEG", "LTI"],
    "BGFA": ["BGFA", "LLCA"],
    "IRSG": ["IRSG", "EIMP"],
    "VStrR": ["VStrR", "DPA"],
    "MStG": ["MStG", "CPM"],
    "JStG": ["JStG", "DPMin"],
    "JStPO": ["JStPO", "PPMin"],
    "OHG": ["OHG", "LAVI"],
    "BGBM": ["BGBM", "LMI"],
    "BöB": ["BöB", "LMP"],
    "EntG": ["EntG", "LEx"],
    "VG": ["VG", "LRCF"],
    "BPG": ["BPG", "LPers"],
    "BGG": ["BGG", "LTF", "OJ", "OG"],
}

# Build reverse lookup alias -> canonical code
ALIAS_TO_CANON: dict[str, str] = {}
for _canon, _aliases in CANON_TO_ALIASES.items():
    for _a in _aliases:
        ALIAS_TO_CANON[_a] = _canon

# Fast regexes for statute extraction
# Matches "Art. 221 ..." or "art. 505 ..." and captures a short window following it
ART_TRIGGER_RE = re.compile(r"\b[Aa]rt\.?\s+(\d+[a-z]?)\b")
TOKEN_RE = re.compile(r"[A-Za-zÄÖÜäöü][A-Za-zÄÖÜäöü0-9]{1,12}")
EXTRA_ART_RE = re.compile(r"(?:,|und|et|e|oder|ou|bis|à|-|–)\s*(\d+[a-z]?)\b")
LAW_CIT_RE = re.compile(r"^Art\.\s*(\d+[a-z]?)\b.*?([A-Za-zÄÖÜäöü0-9\-]+)$")


def load_law_codes(laws_path: Path) -> tuple[set[str], set[str]]:
    """Return (all_law_citations, all_known_code_tokens)."""
    law_cits: set[str] = set()
    codes: set[str] = set(ALIAS_TO_CANON.keys())
    with laws_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cit = r["citation"].strip()
            law_cits.add(cit)
            m = LAW_CIT_RE.match(cit)
            if m:
                code = m.group(2)
                if len(code) >= 2 and any(ch.isalpha() for ch in code):
                    codes.add(code)
                    if code not in ALIAS_TO_CANON:
                        ALIAS_TO_CANON[code] = code
    return law_cits, codes


def parse_law_citation(cit: str) -> tuple[str, str] | None:
    """Parse 'Art. 221 Abs. 1 lit. b StPO' -> ('221', 'StPO')."""
    m = LAW_CIT_RE.match(cit.strip())
    if not m:
        return None
    art, code = m.group(1), m.group(2)
    canon = ALIAS_TO_CANON.get(code, code)
    return art, canon


def get_decision_id(cit: str) -> str:
    """'BGE 137 IV 122 E. 6.2' -> 'BGE 137 IV 122'."""
    idx = cit.find(" E. ")
    if idx != -1:
        return cit[:idx].strip()
    return cit.strip()


def is_bge(cit: str) -> bool:
    return cit.startswith("BGE ")


def extract_statute_pairs(text: str, known_codes: set[str]) -> set[str]:
    """Extract normalized 'art|CANON_CODE' pairs from a German/French/Italian court text."""
    if "rt." not in text and "rt " not in text:
        return set()

    pairs: set[str] = set()
    for m in ART_TRIGGER_RE.finditer(text):
        art1 = m.group(1)
        win_start = m.end()
        # Look ahead up to 55 chars, stopping at sentence/clause boundary
        window = text[win_start : win_start + 55]
        for stop_ch in (";", "\n", ")"):
            p = window.find(stop_ch)
            if p != -1:
                window = window[:p]

        # Find first known code token in window
        found_code = None
        code_pos = len(window)
        for tm in TOKEN_RE.finditer(window):
            tok = tm.group(0)
            if tok in known_codes:
                found_code = ALIAS_TO_CANON[tok]
                code_pos = tm.start()
                break

        if found_code is None:
            continue

        pairs.add(f"{art1}|{found_code}")
        # Also capture co-listed articles before the code (e.g. "Art. 221 und 227 StPO")
        prefix = window[:code_pos]
        if prefix and any(ch.isdigit() for ch in prefix):
            # Only grab numbers not immediately preceded by Abs./al./cpv./Ziff./ch.
            cleaned = re.sub(
                r"\b(?:Abs|al|cpv|Ziff|ch|Satz|phr)\.?\s*\d+[a-z]?", "", prefix
            )
            for em in EXTRA_ART_RE.finditer(cleaned):
                pairs.add(f"{em.group(1)}|{found_code}")

    return pairs


def build_index(
    court_csv: Path,
    known_codes: set[str],
    out_path: Path,
) -> dict[str, Any]:
    t0 = time.time()
    dec_id_to_idx: dict[str, int] = {}
    dec_ids: list[str] = []
    dec_citations: list[list[str]] = []
    dec_is_bge: bytearray = bytearray()

    # Temporary sets per statute -> decision indices
    statute_to_dec_sets: dict[str, set[int]] = defaultdict(set)
    # Also track direct consideration-level hits count for diagnostics
    total_rows = 0
    rows_with_statutes = 0

    with court_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            total_rows += 1
            cit = r["citation"].strip()
            dec_id = get_decision_id(cit)

            dec_idx = dec_id_to_idx.get(dec_id)
            if dec_idx is None:
                dec_idx = len(dec_ids)
                dec_id_to_idx[dec_id] = dec_idx
                dec_ids.append(dec_id)
                dec_citations.append([cit])
                dec_is_bge.append(1 if is_bge(cit) else 0)
            else:
                dec_citations[dec_idx].append(cit)

            pairs = extract_statute_pairs(r["text"], known_codes)
            if pairs:
                rows_with_statutes += 1
                for p in pairs:
                    statute_to_dec_sets[p].add(dec_idx)

            if total_rows % 500_000 == 0:
                dt = time.time() - t0
                print(
                    f"  Scanned {total_rows:,} rows ({len(dec_ids):,} decisions, "
                    f"{len(statute_to_dec_sets):,} unique statutes) in {dt:.1f}s",
                    flush=True,
                )

    # Convert sets to compact sorted uint32 arrays
    statute_to_decs: dict[str, array] = {}
    for k, s in statute_to_dec_sets.items():
        statute_to_decs[k] = array("I", sorted(s))

    dt = time.time() - t0
    print(
        f"Index built in {dt:.1f}s: {total_rows:,} considerations, "
        f"{len(dec_ids):,} decisions, {len(statute_to_decs):,} unique (art|code) keys, "
        f"{rows_with_statutes:,} rows had >=1 statute."
    )

    index_obj = {
        "total_rows": total_rows,
        "dec_ids": dec_ids,
        "dec_citations": dec_citations,
        "dec_is_bge": bytes(dec_is_bge),
        "statute_to_decs": statute_to_decs,
    }
    with out_path.open("wb") as f:
        pickle.dump(index_obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved index to {out_path} ({size_mb:.1f} MB)")
    return index_obj


def retrieve_court_candidates(
    index_obj: dict[str, Any],
    law_items: list[tuple[str, float]],
    max_df: int = 5000,
    max_candidates: int = 10000,
    bge_boost: float = 1.25,
) -> tuple[list[str], dict[str, Any]]:
    """Retrieve compressed court consideration candidates from predicted laws.

    Args:
        law_items: list of (law_citation, weight) sorted by descending relevance.
        max_df: drop ultra-generic statutes appearing in > max_df decisions.
        max_candidates: cap total returned considerations per query.
        bge_boost: multiplier for BGE leading cases when ranking decisions.
    """
    statute_to_decs: dict[str, array] = index_obj["statute_to_decs"]
    dec_citations: list[list[str]] = index_obj["dec_citations"]
    dec_is_bge: bytes = index_obj["dec_is_bge"]
    n_decs = len(dec_citations)

    # Deduplicate to (art|code) keeping max weight
    stat_weights: dict[str, float] = {}
    for cit, w in law_items:
        parsed = parse_law_citation(cit)
        if parsed is None:
            continue
        key = f"{parsed[0]}|{parsed[1]}"
        if key not in stat_weights or w > stat_weights[key]:
            stat_weights[key] = w

    dec_scores: dict[int, float] = defaultdict(float)
    used_statutes = 0
    skipped_high_df = 0

    for key, w in stat_weights.items():
        decs = statute_to_decs.get(key)
        if not decs:
            continue
        df = len(decs)
        if df > max_df:
            skipped_high_df += 1
            continue
        used_statutes += 1
        # Mild log-dampened IDF so rare false-positive statutes don't drown out high-prob core laws
        idf = math.log(1.0 + (n_decs + 1.0) / (df + 50.0))
        contrib = (w ** 2) * (0.35 + 0.65 * (idf / 8.0))
        for d in decs:
            dec_scores[d] += contrib

    # Rank decisions by IDF-weighted overlap score (with mild BGE prior)
    ranked_decs = sorted(
        dec_scores.items(),
        key=lambda kv: kv[1] * (bge_boost if dec_is_bge[kv[0]] else 1.0),
        reverse=True,
    )

    candidates: list[str] = []
    for dec_idx, _score in ranked_decs:
        cits = dec_citations[dec_idx]
        candidates.extend(cits)
        if len(candidates) >= max_candidates:
            candidates = candidates[:max_candidates]
            break

    meta = {
        "n_query_statutes": len(stat_weights),
        "used_statutes": used_statutes,
        "skipped_high_df": skipped_high_df,
        "matched_decisions": len(dec_scores),
        "returned_considerations": len(candidates),
    }
    return candidates, meta


def evaluate_on_val(
    index_obj: dict[str, Any],
    val_csv: Path,
    v3_cand_path: Path,
    law_citation_set: set[str],
) -> None:
    # Load val ground truth
    val_gold: dict[str, tuple[list[str], list[str]]] = {}
    with val_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cits = [c.strip() for c in r["gold_citations"].split(";") if c.strip()]
            g_laws = [c for c in cits if c in law_citation_set]
            g_courts = [c for c in cits if c not in law_citation_set]
            val_gold[r["query_id"]] = (g_laws, g_courts)

    # Load V3 predicted laws
    with gzip.open(v3_cand_path, "rt", encoding="utf-8") as f:
        v3_data = json.load(f)

    total_corpus = index_obj["total_rows"]

    def run_benchmark(
        label: str,
        use_oracle: bool,
        top_k_laws: int,
        max_df: int,
        max_cands: int,
    ) -> None:
        hit_all = 0
        tot_all = 0
        hit_bge = 0
        tot_bge = 0
        hit_bger = 0
        tot_bger = 0
        pool_sizes = []

        for qid, (g_laws, g_courts) in val_gold.items():
            if use_oracle:
                law_items = [(c, 1.0) for c in g_laws]
            else:
                items = sorted(
                    v3_data["val"][qid],
                    key=lambda x: x["rerank_logit"],
                    reverse=True,
                )[:top_k_laws]
                # Weight by sigmoid prob + small floor so top-K all contribute
                law_items = [(it["citation"], 0.25 + float(it["rerank_prob"])) for it in items]

            cands, _ = retrieve_court_candidates(
                index_obj,
                law_items,
                max_df=max_df,
                max_candidates=max_cands,
            )
            cand_set = set(cands)
            pool_sizes.append(len(cand_set))

            for gc in g_courts:
                tot_all += 1
                is_hit = gc in cand_set
                if is_hit:
                    hit_all += 1
                if is_bge(gc):
                    tot_bge += 1
                    if is_hit:
                        hit_bge += 1
                else:
                    tot_bger += 1
                    if is_hit:
                        hit_bger += 1

        avg_pool = sum(pool_sizes) / len(pool_sizes)
        comp = total_corpus / max(avg_pool, 1.0)
        print(
            f"{label:38s} | Pool={avg_pool:7.0f} ({comp:5.0f}x) | "
            f"All={hit_all:3d}/{tot_all} ({hit_all/tot_all:5.1%}) | "
            f"BGE={hit_bge:2d}/{tot_bge} ({hit_bge/tot_bge:5.1%}) | "
            f"BGer={hit_bger:2d}/{tot_bger} ({hit_bger/tot_bger:5.1%})"
        )

    print("\n================ VAL RECALL & COMPRESSION BENCHMARK ================")
    print("Note: Full corpus = 2,476,315 considerations. V4 only searched BGE (96k), so V4 BGer recall = 0%.\n")
    run_benchmark("Oracle Gold Laws (df<=5000, uncapped)", True, 999, 5000, 999999)
    run_benchmark("Oracle Gold Laws (df<=5000, cap=10k)", True, 999, 5000, 10000)
    print("-" * 108)
    for top_k in (15, 25):
        for cap in (5000, 10000, 20000, 999999):
            cap_lbl = "uncap" if cap >= 999999 else f"{cap//1000:2d}k"
            run_benchmark(
                f"V3 Pred Top-{top_k:2d} (df<=5000, cap={cap_lbl})",
                False,
                top_k,
                5000,
                cap,
            )

    # Also check test.csv pool statistics with V3 Top-25, cap=10k
    test_pools = []
    for qid, items in v3_data["test"].items():
        top_items = sorted(items, key=lambda x: x["rerank_logit"], reverse=True)[:25]
        law_items = [(it["citation"], 0.25 + float(it["rerank_prob"])) for it in top_items]
        cands, _ = retrieve_court_candidates(
            index_obj, law_items, max_df=5000, max_candidates=10000
        )
        test_pools.append(len(cands))
    print("\n================ TEST.CSV POOL STATS (V3 Top-25, df<=5000, cap=10k) ================")
    print(
        f"40 test queries: min={min(test_pools):,}, median={sorted(test_pools)[len(test_pools)//2]:,}, "
        f"mean={sum(test_pools)/len(test_pools):,.0f}, max={max(test_pools):,}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & evaluate decision-level statute->court index")
    parser.add_argument("--court-csv", type=Path, default=Path("data/court_considerations.csv"))
    parser.add_argument("--laws-csv", type=Path, default=Path("data/laws_de.csv"))
    parser.add_argument("--val-csv", type=Path, default=Path("data/val.csv"))
    parser.add_argument("--v3-cands", type=Path, default=Path("fusion_v3_candidates.json.gz"))
    parser.add_argument("--index-out", type=Path, default=Path("court_statute_index.pkl"))
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild even if index exists")
    args = parser.parse_args()

    law_cits, known_codes = load_law_codes(args.laws_csv)
    print(f"Loaded {len(law_cits):,} law citations and {len(known_codes):,} known code aliases.")

    if args.index_out.exists() and not args.rebuild:
        print(f"Loading existing index from {args.index_out}...")
        with args.index_out.open("rb") as f:
            index_obj = pickle.load(f)
    else:
        index_obj = build_index(args.court_csv, known_codes, args.index_out)

    evaluate_on_val(index_obj, args.val_csv, args.v3_cands, law_cits)


if __name__ == "__main__":
    main()
