"""Build decision-level concatenated narrative corpus from `data/court_considerations.csv`.

Extracts all non-substantive narrative paragraphs (`E. A / E. B / E. C / E. D / E. I / E. II ...`,
i.e. `is_subst == False` under `parse_court_citation`), concatenates them per `decision_id`,
detects language (`de` / `fr` / `it`), and prints coverage diagnostics against
`court_paragraph_statutes_v1.csv.gz`, `val.csv`, and `train.csv`.

Outputs:
- `court_narratives_v1.csv.gz` (one row per decision with non-empty narrative text)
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

from build_court_statute_attribution import parse_court_citation
from eval_metrics import parse_citations

csv.field_size_limit(sys.maxsize)

LANG_WORD_RE = re.compile(r"[a-zäöüéèêàâùûôîçìò']+")
DE_MARKERS = {
    "der", "die", "das", "und", "ist", "nicht", "eine", "einem", "einer", "sich",
    "mit", "von", "auf", "für", "dem", "den", "des", "als", "auch", "nach",
    "bei", "gemäss", "abs", "beschwerde", "urteil", "bundesgericht", "vorinstanz",
    "oder", "sind", "wird", "werden", "dass", "durch", "eines",
}
FR_MARKERS = {
    "le", "la", "les", "des", "du", "un", "une", "et", "est", "dans", "pour",
    "que", "qui", "par", "sur", "avec", "pas", "plus", "selon", "aux", "au",
    "recours", "arrêt", "tribunal", "consid", "fédéral", "cantonal", "être",
    "ont", "sont", "cette", "cet", "comme", "mais", "ou", "al",
}
IT_MARKERS = {
    "il", "lo", "la", "gli", "del", "della", "delle", "dei", "degli", "nel",
    "nella", "nelle", "che", "non", "per", "con", "una", "uno", "sono", "alla",
    "alle", "dalla", "dalle", "secondo", "cpv", "ricorso", "sentenza", "tribunale",
    "federale", "cantonale", "essere", "anche", "come", "questo", "questa", "cui",
}


def detect_lang(text: str) -> str:
    sample = text[:1500].lower()
    words = LANG_WORD_RE.findall(sample)
    de = fr = it = 0
    for w in words:
        if w in DE_MARKERS:
            de += 1
        if w in FR_MARKERS:
            fr += 1
        if w in IT_MARKERS:
            it += 1
    if fr > de and fr >= it:
        return "fr"
    if it > de and it > fr:
        return "it"
    return "de"


def load_decision_statute_counts(statutes_gz: Path) -> dict[str, int]:
    """Return decision_id -> number of distinct statutes attributed to that decision."""
    dec_stat_counts: dict[str, int] = {}
    if not statutes_gz.exists():
        return dec_stat_counts
    with gzip.open(statutes_gz, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            dec_id = r["decision_id"]
            if dec_id in dec_stat_counts:
                continue
            s_all: set[str] = set()
            for col in ("direct_statutes", "section_statutes", "decision_statutes"):
                v = r[col]
                if v:
                    s_all.update(v.split(";"))
            dec_stat_counts[dec_id] = len(s_all)
    return dec_stat_counts


def load_gold_court_decisions(csv_path: Path) -> set[str]:
    decs: set[str] = set()
    if not csv_path.exists():
        return decs
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for c in parse_citations(r.get("gold_citations", "")):
                if " E. " in c:
                    dec_id, _, _, _ = parse_court_citation(c)
                    decs.add(dec_id)
    return decs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build decision-level narrative corpus")
    parser.add_argument("--court-csv", type=Path, default=Path("data/court_considerations.csv"))
    parser.add_argument(
        "--statutes-gz", type=Path, default=Path("court_paragraph_statutes_v1.csv.gz")
    )
    parser.add_argument("--val-csv", type=Path, default=Path("data/val.csv"))
    parser.add_argument("--train-csv", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--out", type=Path, default=Path("court_narratives_v1.csv.gz"))
    parser.add_argument("--max-chars", type=int, default=4000)
    args = parser.parse_args()

    t0 = time.time()
    all_decisions: set[str] = set()
    bge_decisions: set[str] = set()
    bger_decisions: set[str] = set()

    # decision_id -> list of (e_tag, text)
    dec_narratives: dict[str, list[tuple[str, str]]] = defaultdict(list)
    tag_counter: Counter[str] = Counter()

    total_rows = 0
    subst_rows = 0
    narr_rows = 0
    empty_narr_rows = 0
    no_e_tag_rows = 0

    with args.court_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            total_rows += 1
            cit = r["citation"].strip()
            dec_id, e_tag, top_sec, is_subst = parse_court_citation(cit)
            all_decisions.add(dec_id)
            if dec_id.startswith("BGE "):
                bge_decisions.add(dec_id)
            else:
                bger_decisions.add(dec_id)

            if is_subst:
                subst_rows += 1
            else:
                narr_rows += 1
                txt = (r["text"] or "").strip()
                if not txt:
                    empty_narr_rows += 1
                    continue
                if not e_tag:
                    no_e_tag_rows += 1
                    tag_counter["<NO_E_TAG>"] += 1
                else:
                    tag_counter[top_sec] += 1
                dec_narratives[dec_id].append((e_tag, txt))

            if total_rows % 500_000 == 0:
                print(
                    f"  Scanned {total_rows:,} rows | decisions={len(all_decisions):,} | "
                    f"with_narr={len(dec_narratives):,} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    t_scan = time.time() - t0
    print(f"\n=== Scan Summary ({t_scan:.1f}s) ===")
    print(f"Total rows      : {total_rows:,}")
    print(f"Substantive rows: {subst_rows:,} ({100.0 * subst_rows / total_rows:.2f}%)")
    print(
        f"Narrative rows  : {narr_rows:,} ({100.0 * narr_rows / total_rows:.2f}%), "
        f"empty={empty_narr_rows:,}, no_E_tag={no_e_tag_rows:,}"
    )

    n_all = len(all_decisions)
    n_bge = len(bge_decisions)
    n_bger = len(bger_decisions)
    narr_decs = set(dec_narratives.keys())
    narr_bge = narr_decs & bge_decisions
    narr_bger = narr_decs & bger_decisions

    print(f"\n=== Decision-Level Narrative Coverage ===")
    print(
        f"All decisions : {len(narr_decs):,} / {n_all:,} "
        f"({100.0 * len(narr_decs) / max(n_all, 1):.2f}%)"
    )
    print(
        f"BGE decisions : {len(narr_bge):,} / {n_bge:,} "
        f"({100.0 * len(narr_bge) / max(n_bge, 1):.2f}%)"
    )
    print(
        f"BGer decisions: {len(narr_bger):,} / {n_bger:,} "
        f"({100.0 * len(narr_bger) / max(n_bger, 1):.2f}%)"
    )

    print("\nTop 15 narrative top_section tags:")
    for tag, cnt in tag_counter.most_common(15):
        print(f"  {tag:12s}: {cnt:,}")

    # Load statute counts per decision
    print(f"\nLoading decision statute counts from {args.statutes_gz} ...")
    dec_stat_counts = load_decision_statute_counts(args.statutes_gz)
    narr_with_statutes = sum(1 for d in narr_decs if dec_stat_counts.get(d, 0) > 0)
    print(
        f"Narrative decisions with >=1 statute: {narr_with_statutes:,} / {len(narr_decs):,} "
        f"({100.0 * narr_with_statutes / max(len(narr_decs), 1):.2f}%)"
    )

    # Check gold court decisions coverage
    val_gold_decs = load_gold_court_decisions(args.val_csv)
    train_gold_decs = load_gold_court_decisions(args.train_csv)
    print(
        f"val.csv gold court decisions with narrative  : "
        f"{len(val_gold_decs & narr_decs)} / {len(val_gold_decs)}"
    )
    print(
        f"train.csv gold court decisions with narrative: "
        f"{len(train_gold_decs & narr_decs)} / {len(train_gold_decs)}"
    )

    # Write output
    t_write = time.time()
    lang_counter: Counter[str] = Counter()
    char_lens: list[int] = []
    truncated_cnt = 0

    with gzip.open(args.out, "wt", encoding="utf-8", newline="") as gz:
        writer = csv.writer(gz)
        writer.writerow(
            [
                "decision_id",
                "is_bge",
                "lang",
                "n_narrative_paras",
                "n_statutes",
                "narrative_tags",
                "orig_char_len",
                "narrative_text",
            ]
        )

        for dec_id, parts in dec_narratives.items():
            is_bge_flag = 1 if dec_id.startswith("BGE ") else 0
            tags = ";".join(t for t, _ in parts if t)
            full_text = "\n".join(txt for _, txt in parts)
            orig_len = len(full_text)
            char_lens.append(orig_len)
            if orig_len > args.max_chars:
                truncated_cnt += 1
                text_out = full_text[: args.max_chars]
            else:
                text_out = full_text

            lang = detect_lang(text_out)
            lang_counter[lang] += 1
            n_stat = dec_stat_counts.get(dec_id, 0)

            writer.writerow(
                [
                    dec_id,
                    is_bge_flag,
                    lang,
                    len(parts),
                    n_stat,
                    tags,
                    orig_len,
                    text_out,
                ]
            )

    char_lens.sort()
    n_out = len(char_lens)

    def pct(p: float) -> int:
        if not char_lens:
            return 0
        idx = min(n_out - 1, int(p * n_out))
        return char_lens[idx]

    print(f"\n=== Output Written: {args.out} ({time.time() - t_write:.1f}s) ===")
    print(f"Total narrative decisions written: {n_out:,}")
    print(
        "Language distribution: "
        + ", ".join(
            f"{k}={v:,} ({100.0 * v / max(n_out, 1):.1f}%)"
            for k, v in lang_counter.most_common()
        )
    )
    print(
        f"Char length percentiles: P25={pct(0.25):,}, P50={pct(0.50):,}, "
        f"P75={pct(0.75):,}, P90={pct(0.90):,}, P99={pct(0.99):,}, "
        f"truncated(>{args.max_chars})={truncated_cnt:,}"
    )


if __name__ == "__main__":
    main()
