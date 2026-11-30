"""Generate submission_v3_c7_clean_laws.csv: V3 + C7 (Gated Prior + LawCode Clf) + Noise Filter.

Uses cached `fusion_v3_candidates.json.gz`, applies:
  1. ue/oe bugfix in STATUTE_NAME_TO_CODE
  2. Hard-gated Core-Code Prior (0.10) + DualRidge Law-Code Classifier (0.35) trained on train.csv
  3. HardDrop of N1 (giant technical ordinances) + N1b (pure numeric SR codes) + N2 (empty/repealed)
     + N3 (enactment/transitional/repeal boilerplate), with safety guard (never drop cit_score >= 0.5)
  4. V3 adaptive truncation (ratio=0.75, min_k=3, max_k=15)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from baseline_bm25_laws import DATA_DIR, build_law_texts
from eval_v3_codeprior_local import CANDS_PATH, eval_adaptive, score_v3_with_code_signals
from exp_v07_decompound_codeprior_laws import (
    DualRidgeLawCodeClassifier,
    FixedLawCodeEntityIndex,
    GermanDecompounder,
    extract_gold_law_codes,
)
from exp_v08_noise_filter_laws import apply_noise_to_v3, classify_noise_flags
from fuse_candidates_local import load_candidates, select_adaptive

QUERIES_DE_PATH = Path("queries_de.csv")
OUT_PATH = Path("submission_v3_c7_clean_laws.csv")
OLD_V3_SUB = Path("submission_fusion_v3_adaptive_laws.csv")


def main() -> None:
    print("Loading data & V3 candidates...")
    cands = load_candidates(CANDS_PATH)
    laws_df = pd.read_csv(DATA_DIR / "laws_de.csv")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    q_de_df = pd.read_csv(QUERIES_DE_PATH)
    de_map = dict(zip(q_de_df["query_id"].astype(str), q_de_df["query_de"].astype(str)))

    citations = laws_df["citation"].astype(str).tolist()
    law_citation_set = set(citations)
    law_texts = build_law_texts(laws_df)

    # Noise flags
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

    # Train LawCode classifier on train.csv
    fixed_code_index = FixedLawCodeEntityIndex(citations)
    decompounder = GermanDecompounder(law_texts, min_df=8)
    train_queries = train_df["query"].astype(str).tolist()
    train_gold_codes = extract_gold_law_codes(train_df, law_citation_set)
    clf = DualRidgeLawCodeClassifier(
        tokenizer=decompounder.tokenize_word_and_decomp, min_code_count=3, lam=2.0
    ).fit(train_queries, train_gold_codes)

    val_qids = val_df["query_id"].astype(str).tolist()
    test_qids = test_df["query_id"].astype(str).tolist()
    val_clf_preds = dict(zip(val_qids, clf.predict([de_map[q] for q in val_qids], top_m=10)))
    test_clf_preds = dict(zip(test_qids, clf.predict([de_map[q] for q in test_qids], top_m=10)))

    # Score & filter VAL
    val_c7 = score_v3_with_code_signals(
        cands["val"], de_map, fixed_code_index, clf.code_prior, val_clf_preds,
        use_fixed_code=True, w_prior=0.10, w_clf=0.35, gate_mode="hard",
    )
    val_clean = apply_noise_to_v3(val_c7, cit_to_flags, 1, 1, 1, 1, hard_drop=True)
    val_res = eval_adaptive(val_df, val_clean, law_citation_set, ratio=0.75, min_k=3, max_k=15)
    print(
        f"\n[VAL Sanity Check] Adapt(0.75) Macro F1 = {val_res['f1']:.4f} | "
        f"LawOnly F1 = {val_res['law_f1']:.4f} | avg_K = {val_res['avg_k']:.1f}"
    )

    # Score & filter TEST
    test_c7 = score_v3_with_code_signals(
        cands["test"], de_map, fixed_code_index, clf.code_prior, test_clf_preds,
        use_fixed_code=True, w_prior=0.10, w_clf=0.35, gate_mode="hard",
    )
    test_clean = apply_noise_to_v3(test_c7, cit_to_flags, 1, 1, 1, 1, hard_drop=True)

    rows = []
    for qid in test_qids:
        sel = select_adaptive(test_clean[qid], ratio=0.75, min_k=3, max_k=15)
        assert len(sel) >= 1, f"Empty prediction for {qid}"
        for c in sel:
            assert c in law_citation_set, f"Invalid citation: {c}"
        rows.append({"query_id": qid, "predicted_citations": ";".join(sel)})

    sub_df = pd.DataFrame(rows)
    sub_df.to_csv(OUT_PATH, index=False)
    avg_k = sum(len(r["predicted_citations"].split(";")) for r in rows) / len(rows)
    print(f"\nSaved {OUT_PATH} ({len(sub_df)} rows, avg_K={avg_k:.2f})")

    # Diff vs old V3 adaptive submission
    if OLD_V3_SUB.exists():
        old_df = pd.read_csv(OLD_V3_SUB)
        old_map = dict(zip(old_df["query_id"], old_df["predicted_citations"]))
        new_map = dict(zip(sub_df["query_id"], sub_df["predicted_citations"]))
        changed = 0
        removed_noise = 0
        for qid in test_qids:
            o_set = set(str(old_map[qid]).split(";"))
            n_set = set(str(new_map[qid]).split(";"))
            if o_set != n_set:
                changed += 1
            for c in o_set - n_set:
                if any(cit_to_flags.get(c, (False, False, False, False))):
                    removed_noise += 1
        print(f"Diff vs {OLD_V3_SUB}: {changed}/40 test queries changed | {removed_noise} noise citations purged")
        for sample_q in ("test_007", "test_010"):
            if sample_q in old_map:
                o_list = str(old_map[sample_q]).split(";")
                n_list = str(new_map[sample_q]).split(";")
                print(f"\n  [{sample_q}] old_K={len(o_list)} -> new_K={len(n_list)}")
                print(f"    Removed: {sorted(set(o_list) - set(n_list))}")
                print(f"    Added:   {sorted(set(n_list) - set(o_list))}")


if __name__ == "__main__":
    main()
