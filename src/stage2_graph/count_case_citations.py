"""Count non-self citation counts (in-degree) for every Swiss court decision.

Normalization applied before counting:
1. Source decision IDs (from `citation` column):
   - Strip consideration suffix (` E. ...` or trailing ` E.`).
   - Strip appended decision date (` DD.MM.YYYY`) on older pre-2007 BGer/EVG IDs.
2. Cited target decision IDs (extracted from `text` column across DE/FR/IT):
   - BGE / ATF / DTF -> canonical `BGE <vol> <part> <page>` (e.g. `ATF 137 IV 122` -> `BGE 137 IV 122`).
   - Modern BGer (`1B_210/2023`, `1B 210/2023`) -> canonical `<num><L>_<num>/<yyyy>`.
   - Legacy BGer dot (`4C.245/1999`, `1P.573/1999`) -> canonical `<num><L>.<num>/<yy|yyyy>`.
   - Legacy EVG (`U 236/98`, `I 294/98`, `C 214/99`, etc., restricted to known EVG chamber letters
     to prevent false positives) -> canonical `<L> <num>/<yy|yyyy>`.
3. Self-citation exclusion:
   - Any reference where `target_decision_id == source_decision_id` is ignored.
   - Tracks both `citing_decisions` (number of distinct other decisions citing target)
     and `citing_paragraphs` (total paragraphs from other decisions citing target).

Outputs:
- `court_case_citations_v1.csv.gz`: citation counts for all decisions (in-corpus + external cited).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

csv.field_size_limit(sys.maxsize)

# Normalize source decision IDs
E_SUFFIX_RE = re.compile(r"\s+E\.(?:\s.*)?$")
DATE_SUFFIX_RE = re.compile(r"\s+\d{2}\.\d{2}\.\d{4}$")

# Extract & normalize cited case references in DE / FR / IT text
# 1. BGE / ATF / DTF -> BGE <vol> <part> <page>
BGE_CIT_RE = re.compile(r"\b(?:BGE|ATF|DTF)\s+(\d{1,3})\s+([IVX]+[ab]?)\s+(\d{1,4})\b")
# 2. Modern BGer: e.g. 1B_210/2023 or 1B 210/2023 (year 2000-2029)
BGER_NEW_RE = re.compile(r"\b(\d{1,2}[A-Z])[_\s](\d{1,4}/20[0-2]\d)\b")
# 3. Legacy BGer dot: e.g. 4C.245/1999, 1P.573/1999
BGER_OLD_RE = re.compile(r"\b(\d{1,2}[A-Z])\.(\d{1,4}/(?:19\d\d|20[0-2]\d|\d{2}))\b")
# 4. Legacy EVG: chamber letters B, C, H, I, K, M, P, U followed by num/yy
EVG_OLD_RE = re.compile(r"\b([BCHIKMPU])\s+(\d{1,4}/(?:9\d|0[0-9]|19\d\d|200\d))\b")


def normalize_source_decision_id(cit: str) -> str:
    d = E_SUFFIX_RE.sub("", cit.strip())
    d = DATE_SUFFIX_RE.sub("", d).strip()
    # Normalize internal whitespace just in case
    if d.startswith(("ATF ", "DTF ")):
        d = "BGE " + d[4:]
    return re.sub(r"\s+", " ", d)


def extract_cited_decisions(text: str) -> set[str]:
    cited: set[str] = set()

    # Fast pre-checks to keep 2.47M scan speedy
    if "BGE" in text or "ATF" in text or "DTF" in text:
        for m in BGE_CIT_RE.finditer(text):
            cited.add(f"BGE {m.group(1)} {m.group(2)} {m.group(3)}")

    if "/" in text:
        for m in BGER_NEW_RE.finditer(text):
            cited.add(f"{m.group(1)}_{m.group(2)}")
        for m in BGER_OLD_RE.finditer(text):
            cited.add(f"{m.group(1)}.{m.group(2)}")
        for m in EVG_OLD_RE.finditer(text):
            cited.add(f"{m.group(1)} {m.group(2)}")

    return cited


def main() -> None:
    parser = argparse.ArgumentParser(description="Count normalized non-self case citations")
    parser.add_argument("--court-csv", type=Path, default=Path("data/court_considerations.csv"))
    parser.add_argument("--val-csv", type=Path, default=Path("data/val.csv"))
    parser.add_argument("--train-csv", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--out", type=Path, default=Path("court_case_citations_v1.csv.gz"))
    args = parser.parse_args()

    t0 = time.time()
    corpus_dec_paras: Counter[str] = Counter()
    # Track per-source-decision unique targets to avoid double counting multiple paras in same citing case
    # Since rows of a decision may not be strictly contiguous, map source_dec -> int id and target -> Counter?
    # Better: accumulate (source_dec_id -> set of targets) in memory — ~170k decisions * ~5 avg targets = ~850k strings (~80MB RAM)!
    source_to_targets: dict[str, set[str]] = defaultdict(set)
    citing_paragraphs: Counter[str] = Counter()
    self_citations_skipped = 0
    total_rows = 0

    with args.court_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            total_rows += 1
            src = normalize_source_decision_id(r["citation"])
            corpus_dec_paras[src] += 1

            targets = extract_cited_decisions(r["text"])
            if targets:
                if src in targets:
                    self_citations_skipped += 1
                    targets.discard(src)
                if targets:
                    source_to_targets[src].update(targets)
                    for tgt in targets:
                        citing_paragraphs[tgt] += 1

            if total_rows % 500_000 == 0:
                print(
                    f"  Scanned {total_rows:,} rows ({len(corpus_dec_paras):,} decisions) "
                    f"in {time.time() - t0:.1f}s",
                    flush=True,
                )

    print(
        f"Scan complete in {time.time() - t0:.1f}s: {total_rows:,} rows, "
        f"{len(corpus_dec_paras):,} unique corpus decisions, "
        f"{self_citations_skipped:,} self-citing paragraphs excluded."
    )

    # Aggregate decision-level in-degree (distinct citing decisions)
    citing_decisions: Counter[str] = Counter()
    for _src, tgts in source_to_targets.items():
        for tgt in tgts:
            citing_decisions[tgt] += 1

    all_cases = set(corpus_dec_paras.keys()) | set(citing_decisions.keys())
    in_corpus_cases = set(corpus_dec_paras.keys())

    # Sort by citing_decisions desc, citing_paragraphs desc, decision_id asc
    ranked_cases = sorted(
        all_cases,
        key=lambda d: (-citing_decisions[d], -citing_paragraphs[d], d),
    )

    with gzip.open(args.out, "wt", encoding="utf-8", newline="") as gz:
        w = csv.writer(gz)
        w.writerow(
            [
                "decision_id",
                "case_type",
                "in_corpus",
                "corpus_paragraphs",
                "citing_decisions",
                "citing_paragraphs",
            ]
        )
        for d in ranked_cases:
            ctype = "BGE" if d.startswith("BGE ") else "BGer"
            in_c = 1 if d in in_corpus_cases else 0
            w.writerow(
                [
                    d,
                    ctype,
                    in_c,
                    corpus_dec_paras.get(d, 0),
                    citing_decisions.get(d, 0),
                    citing_paragraphs.get(d, 0),
                ]
            )

    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Saved {args.out} ({size_mb:.2f} MB, {len(ranked_cases):,} total cases)")

    # Summary statistics for in-corpus decisions
    bge_in = [d for d in in_corpus_cases if d.startswith("BGE ")]
    bger_in = [d for d in in_corpus_cases if not d.startswith("BGE ")]
    bge_cited = sum(1 for d in bge_in if citing_decisions[d] > 0)
    bger_cited = sum(1 for d in bger_in if citing_decisions[d] > 0)
    bge_vals = sorted(citing_decisions[d] for d in bge_in)
    bger_vals = sorted(citing_decisions[d] for d in bger_in)

    print("\n================ IN-CORPUS CITATION DISTRIBUTION ================")
    print(
        f"BGE  (n={len(bge_in):7,d}): cited>=1: {bge_cited:6,d} ({bge_cited/len(bge_in):5.1%}) | "
        f"median={bge_vals[len(bge_vals)//2]:4d} | p90={bge_vals[int(len(bge_vals)*0.9)]:4d} | "
        f"max={bge_vals[-1]:,d}"
    )
    print(
        f"BGer (n={len(bger_in):7,d}): cited>=1: {bger_cited:6,d} ({bger_cited/len(bger_in):5.1%}) | "
        f"median={bger_vals[len(bger_vals)//2]:4d} | p90={bger_vals[int(len(bger_vals)*0.9)]:4d} | "
        f"max={bger_vals[-1]:,d}"
    )

    print("\n================ TOP 20 MOST CITED IN-CORPUS CASES ================")
    top_in = [d for d in ranked_cases if d in in_corpus_cases][:20]
    for i, d in enumerate(top_in, 1):
        print(
            f"  {i:2d}. {d:22s} | citing_decisions={citing_decisions[d]:6,d} | "
            f"citing_paragraphs={citing_paragraphs[d]:7,d}"
        )

    print("\n================ TOP 10 MOST CITED IN-CORPUS BGer CASES ================")
    top_bger = [d for d in ranked_cases if d in in_corpus_cases and not d.startswith("BGE ")][:10]
    for i, d in enumerate(top_bger, 1):
        print(
            f"  {i:2d}. {d:22s} | citing_decisions={citing_decisions[d]:6,d} | "
            f"citing_paragraphs={citing_paragraphs[d]:7,d}"
        )

    # Check gold cases in val.csv & train.csv
    for split_name, path in [("val.csv", args.val_csv), ("train.csv", args.train_csv)]:
        gold_bge_decs: set[str] = set()
        gold_bger_decs: set[str] = set()
        with path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                for c in [x.strip() for x in r["gold_citations"].split(";") if x.strip()]:
                    d = normalize_source_decision_id(c)
                    if d in in_corpus_cases:
                        if d.startswith("BGE "):
                            gold_bge_decs.add(d)
                        else:
                            gold_bger_decs.add(d)
        print(f"\n================ GOLD CASES CITATION COUNT: {split_name} ================")
        for lbl, gset in [("Gold BGE ", gold_bge_decs), ("Gold BGer", gold_bger_decs)]:
            if not gset:
                continue
            vals = sorted(citing_decisions[d] for d in gset)
            nz = sum(1 for v in vals if v > 0)
            print(
                f"  {lbl} (n={len(vals):3d}): cited>=1: {nz:3d}/{len(vals)} ({nz/len(vals):5.1%}) | "
                f"median={vals[len(vals)//2]:4d} | mean={sum(vals)/len(vals):6.1f} | max={vals[-1]:,d}"
            )


if __name__ == "__main__":
    main()
