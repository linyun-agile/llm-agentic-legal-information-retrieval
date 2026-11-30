"""V0.8 Experiment: Filtering / Downweighting Noisy Articles in laws_de.csv.

Tests 3 noise categories:
  N1. Giant technical/sectoral ordinances (ArGV 2, TSV, TSchV, VTS, BSV, MStG, MStP, ZV, StSV, 641.711)
      + also audits pure-numeric SR codes (e.g. 641.711, 131.211).
  N2. Repealed / placeholder / ultra-short articles (Aufgehoben, ..., <15 meaningful chars).
  N3. Boilerplate enactment / transitional / repeal clauses (Inkrafttreten, Übergangsbestimmung,
      Aufhebung bisherigen Rechts, Schlussbestimmungen).

Evaluates:
  Part A: Audit of corpus size & gold-citation hit rate on train.csv (1,139) and val.csv (10).
  Part B: Impact on V3 Reranked Union Pool (val.csv, with C7 gated Prior+Clf).
  Part C: Impact on Full laws_de.csv BM25-Word+Char4 + OOF LawCode Clf (train 1,139 + NoExp 780 + val 10),
          comparing both post-retrieval filtering/penalty AND clean-corpus re-indexing.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_bm25_de_entity_laws import CitationEntityIndex, search_doc_ids
from baseline_bm25_laws import (
    BM25_B,
    BM25_K1,
    DATA_DIR,
    FastBM25,
    build_law_texts,
    fold_ascii,
    tokenize_word_and_char4,
)
from eval_metrics import evaluate_ranked_predictions, parse_citations
from eval_v3_codeprior_local import CANDS_PATH, eval_adaptive, score_v3_with_code_signals
from exp_v07_decompound_codeprior_laws import (
    DualRidgeLawCodeClassifier,
    FixedLawCodeEntityIndex,
    GermanDecompounder,
    extract_gold_law_codes,
    fuse_scores,
    is_no_explicit_query,
)
from fuse_candidates_local import load_candidates, to_citation_lists

QUERIES_DE_PATH = Path("queries_de.csv")

# N1: Giant technical / sectoral ordinances
GIANT_NOISE_CODES = frozenset(
    {"ArGV 2", "TSV", "TSchV", "VTS", "BSV", "MStG", "MStP", "ZV", "StSV", "641.711"}
)

# N2: Repealed / placeholder patterns
PLACEHOLDER_RE = re.compile(
    r"^\s*(?:\d+[a-z]?\s*)?(?:aufgehoben|gegenstandslos|\.{2,}|…+|art\.\s*\d+[a-z]?)\s*\d*\s*$",
    re.IGNORECASE,
)

# N3: Enactment / transitional / repeal boilerplate (in title or short text)
BOILERPLATE_RE = re.compile(
    r"\b(?:inkrafttreten|uebergangsbestimmung|ubergangsbestimmung|übergangsbestimmung|"
    r"aufhebung\s+bisherigen\s+rechts|schlussbestimmung|vollzug\s+und\s+inkrafttreten|"
    r"tritt\s+am\s+\d+|wird\s+aufgehoben|werden\s+aufgehoben)\b",
    re.IGNORECASE,
)

NUMERIC_SR_RE = re.compile(r"^\d+(?:\.\d+)+$")


def extract_full_code(citation: str) -> str:
    """Extract law code including multi-token codes like 'ArGV 2'."""
    s = citation.strip()
    if s.endswith(" ArGV 2"):
        return "ArGV 2"
    parts = s.split()
    return parts[-1] if parts else ""


def classify_noise_flags(laws_df: pd.DataFrame) -> dict[str, np.ndarray]:
    n = len(laws_df)
    n1_giant = np.zeros(n, dtype=bool)
    n1_numsr = np.zeros(n, dtype=bool)
    n2_empty = np.zeros(n, dtype=bool)
    n3_boiler = np.zeros(n, dtype=bool)

    cits = laws_df["citation"].fillna("").astype(str).tolist()
    titles = laws_df["title"].fillna("").astype(str).tolist()
    texts = laws_df["text"].fillna("").astype(str).tolist()

    for i, (c, t, x) in enumerate(zip(cits, titles, texts)):
        code = extract_full_code(c)
        if code in GIANT_NOISE_CODES:
            n1_giant[i] = True
        if NUMERIC_SR_RE.match(code):
            n1_numsr[i] = True

        x_strip = x.strip()
        alpha_chars = sum(ch.isalpha() for ch in x_strip)
        if alpha_chars < 15 or PLACEHOLDER_RE.match(x_strip):
            n2_empty[i] = True

        # Check boilerplate in title or text
        t_low = fold_ascii(t)
        x_low = fold_ascii(x_strip)
        if BOILERPLATE_RE.search(t_low) or (len(x_strip) < 250 and BOILERPLATE_RE.search(x_low)):
            n3_boiler[i] = True

    return {
        "n1_giant": n1_giant,
        "n1_numsr": n1_numsr,
        "n2_empty": n2_empty,
        "n3_boiler": n3_boiler,
    }


def apply_noise_to_v3(
    scored_map: dict[str, list[dict]],
    cit_to_flags: dict[str, tuple[bool, bool, bool, bool]],
    pen_n1: float = 0.0,
    pen_n2: float = 0.0,
    pen_n3: float = 0.0,
    pen_numsr: float = 0.0,
    hard_drop: bool = False,
) -> dict[str, list[dict]]:
    out = {}
    for qid, items in scored_map.items():
        new_items = []
        for it in items:
            # Never filter/penalize if explicitly cited in query
            if it.get("cit_score", 0.0) >= 0.5:
                new_items.append(dict(it))
                continue
            f1, f_sr, f2, f3 = cit_to_flags.get(it["citation"], (False, False, False, False))
            pen = 0.0
            if f1:
                pen += pen_n1
            if f_sr:
                pen += pen_numsr
            if f2:
                pen += pen_n2
            if f3:
                pen += pen_n3
            if hard_drop and pen > 0:
                continue
            rec = dict(it)
            rec["fused_score"] = float(it["fused_score"]) - pen
            new_items.append(rec)
        new_items.sort(key=lambda r: r["fused_score"], reverse=True)
        out[qid] = new_items
    return out


def main() -> None:
    print("Loading data...")
    laws_df = pd.read_csv(DATA_DIR / "laws_de.csv")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    q_de_df = pd.read_csv(QUERIES_DE_PATH)
    de_map = dict(zip(q_de_df["query_id"].astype(str), q_de_df["query_de"].astype(str)))

    citations = laws_df["citation"].astype(str).tolist()
    doc_codes = [c.strip().split()[-1] if c.strip() else "" for c in citations]
    law_citation_set = set(citations)
    cit_to_idx = {c: i for i, c in enumerate(citations)}

    # =========================================================================
    # PART A: Audit noise categories
    # =========================================================================
    print("\n" + "=" * 85)
    print("PART A: NOISE CATEGORY AUDIT IN laws_de.csv vs GOLD CITATIONS")
    print("=" * 85)
    flags = classify_noise_flags(laws_df)
    n_laws = len(laws_df)

    train_gold_laws = [
        c for cell in train_df["gold_citations"] for c in parse_citations(cell) if c in law_citation_set
    ]
    val_gold_laws = [
        c for cell in val_df["gold_citations"] for c in parse_citations(cell) if c in law_citation_set
    ]

    for k, label in [
        ("n1_giant", "N1. Giant technical ordinances (10 codes)"),
        ("n1_numsr", "N1b. Pure numeric SR codes (e.g. 641.711)"),
        ("n2_empty", "N2. Repealed / placeholder / <15 alpha chars"),
        ("n3_boiler", "N3. Enactment / transitional / repeal clauses"),
    ]:
        mask = flags[k]
        tr_hits = sum(1 for c in train_gold_laws if mask[cit_to_idx[c]])
        va_hits = sum(1 for c in val_gold_laws if mask[cit_to_idx[c]])
        print(
            f"  {label:46s} | corpus={mask.sum():6d} ({mask.mean()*100:5.2f}%) | "
            f"train_gold={tr_hits:3d}/{len(train_gold_laws)} ({tr_hits/len(train_gold_laws)*100:4.2f}%) | "
            f"val_gold={va_hits:2d}/{len(val_gold_laws)}"
        )

    union_n123 = flags["n1_giant"] | flags["n2_empty"] | flags["n3_boiler"]
    union_all = union_n123 | flags["n1_numsr"]
    for label, mask in [
        ("UNION (N1 + N2 + N3)", union_n123),
        ("UNION (N1 + N1b_numSR + N2 + N3)", union_all),
    ]:
        tr_hits = sum(1 for c in train_gold_laws if mask[cit_to_idx[c]])
        va_hits = sum(1 for c in val_gold_laws if mask[cit_to_idx[c]])
        print(
            f"  {label:46s} | corpus={mask.sum():6d} ({mask.mean()*100:5.2f}%) | "
            f"train_gold={tr_hits:3d}/{len(train_gold_laws)} ({tr_hits/len(train_gold_laws)*100:4.2f}%) | "
            f"val_gold={va_hits:2d}/{len(val_gold_laws)}"
        )

    cit_to_flags = {
        citations[i]: (
            bool(flags["n1_giant"][i]),
            bool(flags["n1_numsr"][i]),
            bool(flags["n2_empty"][i]),
            bool(flags["n3_boiler"][i]),
        )
        for i in range(n_laws)
    }

    # =========================================================================
    # PART B: Test on V3 Reranked Union Pool (val.csv)
    # =========================================================================
    print("\n" + "=" * 85)
    print("PART B: IMPACT ON V3 RERANKED POOL (val.csv, Base = V3 + C7 Gated Prior+Clf)")
    print("=" * 85)
    cands = load_candidates(CANDS_PATH)
    val_cands = cands["val"]
    law_texts = build_law_texts(laws_df)
    fixed_code_index = FixedLawCodeEntityIndex(citations)
    cit_index = CitationEntityIndex(citations, fixed_code_index.valid_codes)

    val_qids = val_df["query_id"].astype(str).tolist()
    val_queries_de = [de_map[qid] for qid in val_qids]
    val_noexp_mask = [
        is_no_explicit_query(q, cit_index, fixed_code_index.valid_codes) for q in val_queries_de
    ]
    val_noexp_df = val_df[val_noexp_mask].reset_index(drop=True)

    decompounder = GermanDecompounder(law_texts, min_df=8)
    train_queries = train_df["query"].astype(str).tolist()
    train_qids = train_df["query_id"].astype(str).tolist()
    train_gold_codes = extract_gold_law_codes(train_df, law_citation_set)

    full_clf = DualRidgeLawCodeClassifier(
        tokenizer=decompounder.tokenize_word_and_decomp, min_code_count=3, lam=2.0
    ).fit(train_queries, train_gold_codes)
    val_clf_preds = dict(zip(val_qids, full_clf.predict(val_queries_de, top_m=10)))

    # Check how many noise items exist in V3 val candidate pool!
    v3_noise_counts = {k: 0 for k in ("n1_giant", "n1_numsr", "n2_empty", "n3_boiler")}
    v3_total = 0
    for qid, items in val_cands.items():
        for it in items:
            v3_total += 1
            f1, fsr, f2, f3 = cit_to_flags.get(it["citation"], (False, False, False, False))
            v3_noise_counts["n1_giant"] += int(f1)
            v3_noise_counts["n1_numsr"] += int(fsr)
            v3_noise_counts["n2_empty"] += int(f2)
            v3_noise_counts["n3_boiler"] += int(f3)
    print(f"  Noise items inside V3 val pool (total={v3_total}): {v3_noise_counts}")

    v3_base = score_v3_with_code_signals(
        val_cands, de_map, fixed_code_index, full_clf.code_prior, val_clf_preds,
        use_fixed_code=False, w_prior=0.0, w_clf=0.0, gate_mode="none",
    )
    v3_c7 = score_v3_with_code_signals(
        val_cands, de_map, fixed_code_index, full_clf.code_prior, val_clf_preds,
        use_fixed_code=True, w_prior=0.10, w_clf=0.35, gate_mode="hard",
    )

    v3_tests = [
        ("V3 Baseline (no filter)", v3_base),
        ("V3 Baseline + HardDrop(N1+N2+N3)", apply_noise_to_v3(v3_base, cit_to_flags, 1, 1, 1, 0, hard_drop=True)),
        ("V3 Baseline + HardDrop(N1+SR+N2+N3)", apply_noise_to_v3(v3_base, cit_to_flags, 1, 1, 1, 1, hard_drop=True)),
        ("V3+C7 (no filter)", v3_c7),
        ("V3+C7 + HardDrop(N1+N2+N3)", apply_noise_to_v3(v3_c7, cit_to_flags, 1, 1, 1, 0, hard_drop=True)),
        ("V3+C7 + SoftPen(N1=0.2,N2=0.3,N3=0.15)", apply_noise_to_v3(v3_c7, cit_to_flags, 0.2, 0.3, 0.15, 0.0, hard_drop=False)),
        ("V3+C7 + HardDrop(N1+SR+N2+N3)", apply_noise_to_v3(v3_c7, cit_to_flags, 1, 1, 1, 1, hard_drop=True)),
    ]

    print(f"\n  {'Config':40s} | {'ALL F1@10':>9s} {'ALL R@20':>8s} | {'Adapt(0.75)':>11s} {'avgK':>5s} | {'NoExp Adapt':>11s}")
    print("  " + "-" * 96)
    for label, smap in v3_tests:
        rc = to_citation_lists(smap)
        m10 = evaluate_ranked_predictions(val_df, rc, top_k=10, law_citation_set=law_citation_set, verbose=False)
        ad_all = eval_adaptive(val_df, smap, law_citation_set, ratio=0.75)
        ad_ne = eval_adaptive(val_noexp_df, smap, law_citation_set, ratio=0.75)
        print(
            f"  {label:40s} | {m10['macro_f1']:9.4f} {m10['law_recall@20']:8.4f} | "
            f"{ad_all['f1']:11.4f} {ad_all['avg_k']:5.1f} | {ad_ne['f1']:11.4f}"
        )

    # =========================================================================
    # PART C: Full laws_de.csv BM25-Word+Char4 + OOF Clf on train (1,139) & val (10)
    # =========================================================================
    print("\n" + "=" * 85)
    print("PART C: FULL CORPUS BM25 (train N=1,139 / NoExp N=780 / val N=10)")
    print("=" * 85)

    train_noexp_mask = [
        is_no_explicit_query(q, cit_index, fixed_code_index.valid_codes) for q in train_queries
    ]
    train_noexp_df = train_df[train_noexp_mask].reset_index(drop=True)

    # 5-fold OOF classifier
    rng = np.random.default_rng(42)
    folds = np.array_split(rng.permutation(len(train_df)), 5)
    train_oof_priors = [{} for _ in range(len(train_df))]
    train_oof_preds = [{} for _ in range(len(train_df))]
    for val_idx in folds:
        val_set = set(val_idx.tolist())
        tr_idx = [i for i in range(len(train_df)) if i not in val_set]
        clf = DualRidgeLawCodeClassifier(
            tokenizer=decompounder.tokenize_word_and_decomp, min_code_count=3, lam=2.0
        ).fit([train_queries[i] for i in tr_idx], [train_gold_codes[i] for i in tr_idx])
        preds = clf.predict([train_queries[i] for i in val_idx], top_m=10)
        for i_orig, p_dict in zip(val_idx, preds):
            train_oof_priors[i_orig] = clf.code_prior
            train_oof_preds[i_orig] = p_dict
    val_priors = [full_clf.code_prior for _ in range(len(val_df))]
    val_preds = [val_clf_preds[qid] for qid in val_qids]

    # 1) Full corpus BM25 (unfiltered)
    print("  Indexing FULL laws_de.csv (175,933 docs)...")
    bm25_full = FastBM25(
        tokenizer=tokenize_word_and_char4, k1=BM25_K1, b=BM25_B, min_df=2, max_df_ratio=0.5
    ).fit(law_texts)
    tr_full = search_doc_ids(bm25_full, train_queries, train_qids, top_n=300)
    va_full = search_doc_ids(bm25_full, val_queries_de, val_qids, top_n=300)

    # 2) Cleaned corpus BM25 (drop N1+N2+N3 BEFORE indexing!)
    keep_mask = ~union_n123
    clean_idx = np.where(keep_mask)[0]
    clean_texts = [law_texts[i] for i in clean_idx]
    print(f"  Indexing CLEAN laws_de.csv ({len(clean_texts):,} docs, dropped {(~keep_mask).sum():,})...")
    bm25_clean = FastBM25(
        tokenizer=tokenize_word_and_char4, k1=BM25_K1, b=BM25_B, min_df=2, max_df_ratio=0.5
    ).fit(clean_texts)
    tr_clean_raw = search_doc_ids(bm25_clean, train_queries, train_qids, top_n=300)
    va_clean_raw = search_doc_ids(bm25_clean, val_queries_de, val_qids, top_n=300)
    # Map clean doc_ids back to original laws_de.csv doc_ids
    tr_clean = {qid: [int(clean_idx[d]) for d in ds] for qid, ds in tr_clean_raw.items()}
    va_clean = {qid: [int(clean_idx[d]) for d in ds] for qid, ds in va_clean_raw.items()}

    # Helper to filter post-retrieval doc_id lists
    def mask_ranked(ranked_dict: dict[str, list[int]], drop_mask: np.ndarray) -> dict[str, list[int]]:
        return {qid: [d for d in ds if not drop_mask[d]] for qid, ds in ranked_dict.items()}

    bm25_configs = [
        ("1. V0.6 Baseline (Full corpus, no Clf)", tr_full, va_full, 0.0, 0.0),
        ("2. V0.6 + PostFilter(N1+N2+N3)", mask_ranked(tr_full, union_n123), mask_ranked(va_full, union_n123), 0.0, 0.0),
        ("3. V0.6 + CleanReindex(N1+N2+N3)", tr_clean, va_clean, 0.0, 0.0),
        ("4. V0.6 + PostFilter(N1+SR+N2+N3)", mask_ranked(tr_full, union_all), mask_ranked(va_full, union_all), 0.0, 0.0),
        ("5. V0.7 (Full + Prior0.008 + Clf0.018)", tr_full, va_full, 0.008, 0.018),
        ("6. V0.7 + CleanReindex(N1+N2+N3)", tr_clean, va_clean, 0.008, 0.018),
        ("7. V0.7 + PostFilter(N1+SR+N2+N3)", mask_ranked(tr_full, union_all), mask_ranked(va_full, union_all), 0.008, 0.018),
    ]

    hdr = (
        f"  {'Config':42s} | {'Tr-ALL F1@5':>11s} {'Tr-ALL R@100':>12s} | "
        f"{'Tr-NoExp F1@5':>13s} {'Tr-NoExp R@100':>14s} | {'Val-ALL F1@3':>12s} {'Val-NoExp R@100':>15s}"
    )
    print("\n" + hdr)
    print("  " + "-" * (len(hdr) - 2))
    for label, tr_d, va_d, wp, wc in bm25_configs:
        tr_r = fuse_scores(
            tr_d, None, train_queries, train_qids, citations, doc_codes,
            cit_index, fixed_code_index, train_oof_priors, train_oof_preds,
            w_char4=1.0, w_decomp=0.0, w_explicit_code=0.012, w_cit=0.06, w_prior=wp, w_clf=wc,
        )
        va_r = fuse_scores(
            va_d, None, val_queries_de, val_qids, citations, doc_codes,
            cit_index, fixed_code_index, val_priors, val_preds,
            w_char4=1.0, w_decomp=0.0, w_explicit_code=0.012, w_cit=0.06, w_prior=wp, w_clf=wc,
        )
        m_tr = evaluate_ranked_predictions(train_df, tr_r, top_k=5, law_citation_set=law_citation_set, verbose=False)
        m_ne = evaluate_ranked_predictions(train_noexp_df, tr_r, top_k=5, law_citation_set=law_citation_set, verbose=False)
        m_va = evaluate_ranked_predictions(val_df, va_r, top_k=3, law_citation_set=law_citation_set, verbose=False)
        m_vane = evaluate_ranked_predictions(val_noexp_df, va_r, top_k=5, law_citation_set=law_citation_set, verbose=False)
        print(
            f"  {label:42s} | {m_tr['macro_f1']:11.4f} {m_tr['law_recall@100']:12.4f} | "
            f"{m_ne['macro_f1']:13.4f} {m_ne['law_recall@100']:14.4f} | "
            f"{m_va['macro_f1']:12.4f} {m_vane['law_recall@100']:15.4f}"
        )


if __name__ == "__main__":
    main()
