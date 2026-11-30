"""Recover paragraph-level statute attribution for `data/court_considerations.csv`.

Solves two structural issues in the Swiss court corpus (2.47M paragraphs):
1. Multi-paragraph decisions: statutes are often cited only in an earlier or
   parent section (e.g. E. 1, E. 3, or E. A/B/C), while substantive reasoning
   paragraphs (e.g. E. 3.2.2) omit the article number.
2. Narrative headers: `E. A / E. B / E. C / E. D / E. I / E. II / E. III ...`
   (15.5% of the corpus) are procedural/factual summaries that appear 0/159 times
   in train+val gold citations, yet may still mention key statutes.

Strategy ("Extract from ALL, Emit Substantive with 3-Tier Attribution"):
- Scan ALL paragraphs of every decision (including narrative E. A/B/C) to extract
  normalized `(art|CANON_CODE)` statute pairs across DE/FR/IT/legacy aliases.
- Filter output to substantive considerations (digit-start `E.` tags, keeping
  legacy BGE tags like `E. 2c` / `E. 1b`).
- Attribute statutes to each substantive paragraph in 3 non-overlapping tiers:
    * direct_statutes   : mentioned directly in this paragraph's own text
    * section_statutes  : mentioned in other paragraphs of the same top-level
                          section (e.g. `E. 3.*`), excluding direct
    * decision_statutes : mentioned elsewhere in the same decision (including
                          `E. A/B/C`, `E. 1`, other sections), excluding direct
                          and section

Outputs:
- `court_paragraph_statutes_v1.csv.gz` (one row per substantive paragraph)
- Evaluation report on `train.csv` + `val.csv` gold `(law, court)` linkage.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
import re
import sys
import time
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
    "AVIG": ["AVIG", "LACI", "LADI"],
    "USG": ["USG", "LPE", "LPAmb"],
    "VwVG": ["VwVG", "PA"],
    "DBG": ["DBG", "LIFD"],
    "StHG": ["StHG", "LHID", "LAID"],
    "AIG": ["AIG", "LEI", "AuG", "LEtr", "ANAG", "LSEE", "LStrI", "LStr"],
    "AsylG": ["AsylG", "LAsi"],
    "SVG": ["SVG", "LCR", "LCStr"],
    "BetmG": ["BetmG", "LStup"],
    "UWG": ["UWG", "LCD", "LCSI"],
    "KG": ["KG", "LCart"],
    "URG": ["URG", "LDA"],
    "MSchG": ["MSchG", "LPM"],
    "PatG": ["PatG", "LBI"],
    "DSG": ["DSG", "LPD"],
    "BankG": ["BankG", "LB"],
    "GwG": ["GwG", "LBA", "LRD"],
    "BEHG": ["BEHG", "LBVM"],
    "FinfraG": ["FinfraG", "LIMF", "LInFi"],
    "FIDLEG": ["FIDLEG", "LSFin", "LSerFi"],
    "FINMAG": ["FINMAG", "LFINMA"],
    "VVG": ["VVG", "LCA"],
    "BVG": ["BVG", "LPP"],
    "RPG": ["RPG", "LAT", "LPT"],
    "GSchG": ["GSchG", "LEaux", "LPAc"],
    "WaG": ["WaG", "LFo"],
    "NHG": ["NHG", "LPN"],
    "MWSTG": ["MWSTG", "LTVA", "LIVA"],
    "VStG": ["VStG", "LIA", "LIP"],
    "FusG": ["FusG", "LFus"],
    "PartG": ["PartG", "LPart", "LUD"],
    "BüG": ["BüG", "LN", "LCit"],
    "LugÜ": ["LugÜ", "CL"],
    "EMRK": ["EMRK", "CEDH", "CEDU"],
    "GG": ["GG"],
    "MVG": ["MVG", "LAM"],
    "EO": ["EO", "LAPG", "LIPG"],
    "EOG": ["EOG", "LAPG", "LIPG"],
    "FamZG": ["FamZG", "LAFam"],
    "ArG": ["ArG", "LTr", "LL"],
    "GlG": ["GlG", "LEg", "LPar"],
    "BEG": ["BEG", "LTI"],
    "BGFA": ["BGFA", "LLCA"],
    "IRSG": ["IRSG", "EIMP", "AIMP"],
    "VStrR": ["VStrR", "DPA"],
    "MStG": ["MStG", "CPM"],
    "JStG": ["JStG", "DPMin"],
    "JStPO": ["JStPO", "PPMin"],
    "OHG": ["OHG", "LAVI"],
    "BGBM": ["BGBM", "LMI"],
    "BöB": ["BöB", "LMP", "LAPub"],
    "EntG": ["EntG", "LEx"],
    "VG": ["VG", "LRCF"],
    "BPG": ["BPG", "LPers"],
}

ALIAS_TO_CANON: dict[str, str] = {}
for _canon, _aliases in CANON_TO_ALIASES.items():
    for _a in _aliases:
        ALIAS_TO_CANON[_a] = _canon

ART_TRIGGER_RE = re.compile(r"\b[Aa]?[Aa]rt\.?\s+(\d+[a-z]?)\b")
TOKEN_RE = re.compile(r"[A-Za-zÄÖÜäöü][A-Za-zÄÖÜäöü0-9]{1,12}")
EXTRA_ART_RE = re.compile(r"(?:,|und|et|e|oder|ou|o|bis|à|a|-|–)\s*(\d+[a-z]?)\b")
LAW_CIT_RE = re.compile(r"^a?Art\.\s*(\d+[a-z]?)\b.*?([A-Za-zÄÖÜäöü0-9\-]+)$")
SECTION_SPLIT_RE = re.compile(r"[\.\s/]")


def load_law_codes(laws_path: Path) -> tuple[set[str], set[str]]:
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
    m = LAW_CIT_RE.match(cit.strip())
    if not m:
        return None
    art, code = m.group(1), m.group(2)
    return art, ALIAS_TO_CANON.get(code, code)


def parse_court_citation(cit: str) -> tuple[str, str, str, bool]:
    """Return (decision_id, e_tag, top_section, is_substantive).

    `is_substantive` is True iff the citation has ` E. ` followed by a digit
    (including legacy BGE tags like `2c`, `1b`), filtering out narrative tags
    like `E. A`, `E. B`, `E. C`, `E. I`, `E. II`, `E. III`, and no-E. rows.
    """
    idx = cit.find(" E. ")
    if idx == -1:
        return cit.strip(), "", "", False
    dec_id = cit[:idx].strip()
    e_tag = cit[idx + 4 :].strip()
    if not e_tag:
        return dec_id, "", "", False
    top_sec = SECTION_SPLIT_RE.split(e_tag, maxsplit=1)[0]
    is_subst = e_tag[0].isdigit()
    return dec_id, e_tag, top_sec, is_subst


def extract_statute_pairs(text: str, known_codes: set[str]) -> tuple[str, ...]:
    if "rt." not in text and "rt " not in text:
        return ()

    pairs: set[str] = set()
    for m in ART_TRIGGER_RE.finditer(text):
        art1 = m.group(1)
        win_start = m.end()
        window = text[win_start : win_start + 55]
        for stop_ch in (";", "\n", ")"):
            p = window.find(stop_ch)
            if p != -1:
                window = window[:p]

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
        prefix = window[:code_pos]
        if prefix and any(ch.isdigit() for ch in prefix):
            cleaned = re.sub(
                r"\b(?:Abs|al|cpv|Ziff|ch|Satz|phr|lett|lit)\.?\s*\d+[a-z]?", "", prefix
            )
            for em in EXTRA_ART_RE.finditer(cleaned):
                pairs.add(f"{em.group(1)}|{found_code}")

    return tuple(sorted(pairs))


def build_paragraph_attributions(
    court_csv: Path,
    known_codes: set[str],
    out_path: Path,
) -> dict[str, Any]:
    """Scan court_considerations.csv once, recover 3-tier statute labels, and write csv.gz."""
    t0 = time.time()

    # Group per decision: dec_id -> list of (cit, e_tag, top_sec, is_subst, direct_pairs)
    dec_rows: dict[str, list[tuple[str, str, str, bool, tuple[str, ...]]]] = defaultdict(list)

    total_rows = 0
    substantive_rows = 0
    narrative_rows = 0
    narrative_with_statutes = 0

    with court_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            total_rows += 1
            cit = r["citation"].strip()
            dec_id, e_tag, top_sec, is_subst = parse_court_citation(cit)
            pairs = extract_statute_pairs(r["text"], known_codes)
            dec_rows[dec_id].append((cit, e_tag, top_sec, is_subst, pairs))

            if is_subst:
                substantive_rows += 1
            else:
                narrative_rows += 1
                if pairs:
                    narrative_with_statutes += 1

            if total_rows % 500_000 == 0:
                print(
                    f"  Scanned {total_rows:,} rows ({len(dec_rows):,} decisions) "
                    f"in {time.time() - t0:.1f}s",
                    flush=True,
                )

    t_scan = time.time() - t0
    print(
        f"Scan done in {t_scan:.1f}s: {total_rows:,} total rows "
        f"({substantive_rows:,} substantive, {narrative_rows:,} narrative filtered; "
        f"{narrative_with_statutes:,} narrative rows contributed statutes)."
    )

    # Second phase (in-memory, fast): compute 3-tier attribution per substantive row & write csv.gz
    t1 = time.time()
    n_direct = 0
    n_section_recovered = 0
    n_decision_recovered = 0
    n_any_statute = 0
    n_no_statute = 0
    bge_subst = 0
    bger_subst = 0

    # Also build lightweight evaluation structures in memory for immediate train+val benchmark
    # cit -> (direct_set, section_set, decision_set, dec_id)
    # To keep RAM small, only store inverted index: statute -> list of (para_idx, tier)
    # tier: 1=direct, 2=section, 3=decision
    para_cits: list[str] = []
    para_is_bge: bytearray = bytearray()
    statute_tier_postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

    with gzip.open(out_path, "wt", encoding="utf-8", newline="") as gz:
        writer = csv.writer(gz)
        writer.writerow(
            [
                "citation",
                "decision_id",
                "is_bge",
                "e_tag",
                "top_section",
                "direct_statutes",
                "section_statutes",
                "decision_statutes",
            ]
        )

        for dec_id, items in dec_rows.items():
            is_bge_flag = 1 if dec_id.startswith("BGE ") else 0

            # Aggregate statutes at decision level (ALL paragraphs incl. narrative E. A/B/C)
            # and at top_section level
            dec_statutes: set[str] = set()
            sec_statutes: dict[str, set[str]] = defaultdict(set)
            for _cit, _e_tag, top_sec, _is_subst, pairs in items:
                if pairs:
                    dec_statutes.update(pairs)
                    if top_sec:
                        sec_statutes[top_sec].update(pairs)

            for cit, e_tag, top_sec, is_subst, pairs in items:
                if not is_subst:
                    continue

                para_idx = len(para_cits)
                para_cits.append(cit)
                para_is_bge.append(is_bge_flag)
                if is_bge_flag:
                    bge_subst += 1
                else:
                    bger_subst += 1

                direct_set = set(pairs)
                section_only = (sec_statutes.get(top_sec, set()) - direct_set) if top_sec else set()
                decision_only = dec_statutes - direct_set - section_only

                if direct_set:
                    n_direct += 1
                if section_only:
                    n_section_recovered += 1
                if decision_only:
                    n_decision_recovered += 1
                if direct_set or section_only or decision_only:
                    n_any_statute += 1
                else:
                    n_no_statute += 1

                writer.writerow(
                    [
                        cit,
                        dec_id,
                        is_bge_flag,
                        e_tag,
                        top_sec,
                        ";".join(sorted(direct_set)),
                        ";".join(sorted(section_only)),
                        ";".join(sorted(decision_only)),
                    ]
                )

                for s in direct_set:
                    statute_tier_postings[s].append((para_idx, 1))
                for s in section_only:
                    statute_tier_postings[s].append((para_idx, 2))
                for s in decision_only:
                    statute_tier_postings[s].append((para_idx, 3))

    dt_write = time.time() - t1
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"\nWrote {out_path} ({size_mb:.1f} MB) in {dt_write:.1f}s")
    print(f"=== Paragraph-Level Statute Attribution Summary ({substantive_rows:,} substantive paragraphs) ===")
    print(f"  BGE substantive : {bge_subst:,} | BGer substantive: {bger_subst:,}")
    print(f"  Has direct_statutes   (Tier 1): {n_direct:,} ({n_direct/substantive_rows:.1%})")
    print(f"  Gained section_stat   (Tier 2): {n_section_recovered:,} ({n_section_recovered/substantive_rows:.1%})")
    print(f"  Gained decision_stat  (Tier 3): {n_decision_recovered:,} ({n_decision_recovered/substantive_rows:.1%})")
    print(f"  Total with >=1 statute        : {n_any_statute:,} ({n_any_statute/substantive_rows:.1%})")
    print(f"  Still 0 statutes              : {n_no_statute:,} ({n_no_statute/substantive_rows:.1%})")

    return {
        "para_cits": para_cits,
        "para_is_bge": para_is_bge,
        "statute_tier_postings": statute_tier_postings,
        "total_substantive": substantive_rows,
    }


def evaluate_attributions(
    eval_obj: dict[str, Any],
    splits: list[tuple[str, Path]],
) -> None:
    """Evaluate Direct-only vs Direct+Section vs 3-Tier Weighted vs Flat Decision on train & val."""
    para_cits: list[str] = eval_obj["para_cits"]
    para_is_bge: bytearray = eval_obj["para_is_bge"]
    postings: dict[str, list[tuple[int, int]]] = eval_obj["statute_tier_postings"]
    n_paras = eval_obj["total_substantive"]
    cit_to_idx = {c: i for i, c in enumerate(para_cits)}

    configs = [
        ("M0: Direct only (Tier 1)", {1: 1.0, 2: 0.0, 3: 0.0}),
        ("M1: Direct + Section (Tier 1+2)", {1: 1.0, 2: 0.65, 3: 0.0}),
        ("M2: Flat Decision (all tiers=1.0)", {1: 1.0, 2: 1.0, 3: 1.0}),
        ("M3: 3-Tier Weighted (1.0 / 0.65 / 0.30)", {1: 1.0, 2: 0.65, 3: 0.30}),
    ]

    for split_name, path in splits:
        queries: list[tuple[str, set[str], list[int]]] = []
        with path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cits = [c.strip() for c in r["gold_citations"].split(";") if c.strip()]
                g_courts = [cit_to_idx[c] for c in cits if c in cit_to_idx]
                g_laws = [c for c in cits if c not in cit_to_idx]
                if not g_courts:
                    continue
                law_keys = {f"{p[0]}|{p[1]}" for l in g_laws if (p := parse_law_citation(l))}
                if not law_keys:
                    continue
                queries.append((r["query_id"], law_keys, g_courts))

        tot_gold = sum(len(gc) for _, _, gc in queries)
        tot_bge = sum(1 for _, _, gc in queries for i in gc if para_is_bge[i])
        tot_bger = tot_gold - tot_bge
        print(
            f"\n================ ORACLE STATUTE->PARAGRAPH BENCHMARK: {split_name} "
            f"({len(queries)} queries, {tot_gold} gold paras: BGE={tot_bge}, BGer={tot_bger}) ================"
        )
        print(
            f"{'Method':42s} | {'R@100':>6s} | {'R@500':>6s} | {'R@1k':>6s} | "
            f"{'R@5k':>6s} | {'R@10k':>6s} | {'R@All':>6s} | {'MedRank':>7s}"
        )
        print("-" * 106)

        for label, tier_w in configs:
            hits_at = {100: 0, 500: 0, 1000: 0, 5000: 0, 10000: 0, 99999999: 0}
            hit_ranks: list[int] = []

            for _qid, law_keys, g_courts in queries:
                scores: dict[int, float] = defaultdict(float)
                for lk in law_keys:
                    plist = postings.get(lk)
                    if not plist:
                        continue
                    # Count active postings for IDF
                    df = len(plist)
                    if df > 80_000:
                        continue
                    idf = math.log(1.0 + (n_paras + 1.0) / (df + 100.0))
                    for pidx, tier in plist:
                        w = tier_w[tier]
                        if w > 0.0:
                            scores[pidx] += w * idf

                # Rank paragraphs by score (with slight BGE tie-break prior)
                ranked = sorted(
                    scores.items(),
                    key=lambda kv: kv[1] * (1.15 if para_is_bge[kv[0]] else 1.0),
                    reverse=True,
                )
                rank_map = {pidx: r + 1 for r, (pidx, _) in enumerate(ranked)}
                for gc in g_courts:
                    rk = rank_map.get(gc)
                    if rk is not None:
                        hit_ranks.append(rk)
                        for k in hits_at:
                            if rk <= k:
                                hits_at[k] += 1

            med_rank = sorted(hit_ranks)[len(hit_ranks) // 2] if hit_ranks else -1
            print(
                f"{label:42s} | "
                f"{hits_at[100]/tot_gold:6.1%} | "
                f"{hits_at[500]/tot_gold:6.1%} | "
                f"{hits_at[1000]/tot_gold:6.1%} | "
                f"{hits_at[5000]/tot_gold:6.1%} | "
                f"{hits_at[10000]/tot_gold:6.1%} | "
                f"{hits_at[99999999]/tot_gold:6.1%} | "
                f"{med_rank:7d}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Recover paragraph-level statute attributions")
    parser.add_argument("--court-csv", type=Path, default=Path("data/court_considerations.csv"))
    parser.add_argument("--laws-csv", type=Path, default=Path("data/laws_de.csv"))
    parser.add_argument("--train-csv", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--val-csv", type=Path, default=Path("data/val.csv"))
    parser.add_argument(
        "--out", type=Path, default=Path("court_paragraph_statutes_v1.csv.gz")
    )
    args = parser.parse_args()

    law_cits, known_codes = load_law_codes(args.laws_csv)
    print(f"Loaded {len(law_cits):,} law citations and {len(known_codes):,} known code aliases.")

    eval_obj = build_paragraph_attributions(args.court_csv, known_codes, args.out)
    evaluate_attributions(
        eval_obj,
        [("val.csv", args.val_csv), ("train.csv", args.train_csv)],
    )


if __name__ == "__main__":
    main()
