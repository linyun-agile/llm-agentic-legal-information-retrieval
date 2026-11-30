"""Pure-Translation BM25 Baseline (English -> German Queries) over laws_de.csv.

Reuses FastBM25 and the three tokenizers from baseline_bm25_laws.py,
replacing English val/test queries with their German translations in queries_de.csv.
Evaluates on val.csv (German-translated queries -> German laws_de.csv)
and generates submission_bm25_de_laws.csv on test.csv.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from baseline_bm25_laws import (
    BM25_B,
    BM25_K1,
    DATA_DIR,
    TOP_N_CANDIDATES,
    FastBM25,
    build_law_texts,
    tokenize_basic,
    tokenize_norm_stem,
    tokenize_word_and_char4,
)
from eval_metrics import evaluate_ranked_predictions, sweep_top_k

QUERIES_DE_PATH = Path("queries_de.csv")


def main():
    print(f"DATA_DIR={DATA_DIR}")
    print(f"QUERIES_DE_PATH={QUERIES_DE_PATH}")

    laws_df = pd.read_csv(DATA_DIR / "laws_de.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    q_de_df = pd.read_csv(QUERIES_DE_PATH)

    de_map = dict(zip(q_de_df["query_id"].astype(str), q_de_df["query_de"].astype(str)))

    val_qids = val_df["query_id"].astype(str).tolist()
    val_queries_de = [de_map[qid] for qid in val_qids]

    test_qids = test_df["query_id"].astype(str).tolist()
    test_queries_de = [de_map[qid] for qid in test_qids]

    citations = laws_df["citation"].astype(str).tolist()
    law_citation_set = set(citations)
    law_texts = build_law_texts(laws_df)

    methods = [
        ("BM25-Word (Basic Regex)", tokenize_basic, 1, 0.8),
        ("BM25-Word+Norm+Stem", tokenize_norm_stem, 1, 0.8),
        ("BM25-Word+Char4", tokenize_word_and_char4, 2, 0.5),
    ]

    best_name = None
    best_model = None
    best_k = 15
    best_val_f1 = -1.0
    summary_rows = []

    for name, tok_fn, min_df, max_df_ratio in methods:
        print(f"\n{'=' * 70}")
        print(f"Building index: {name}")
        model = FastBM25(
            tokenizer=tok_fn,
            k1=BM25_K1,
            b=BM25_B,
            min_df=min_df,
            max_df_ratio=max_df_ratio,
        ).fit(law_texts)

        print(f"\n[VAL-DE - Translated German->German, N={len(val_df)}] Searching ...")
        val_ranked = model.search(val_queries_de, val_qids, citations, top_n=TOP_N_CANDIDATES)
        val_k, val_m = sweep_top_k(
            val_df, val_ranked, law_citation_set=law_citation_set, name=f"{name} [VAL-DE]"
        )
        evaluate_ranked_predictions(
            val_df, val_ranked, top_k=val_k, law_citation_set=law_citation_set, name=f"{name} [VAL-DE]"
        )

        summary_rows.append(
            {
                "method": name,
                "val_best_k": val_k,
                "val_macro_f1": val_m["macro_f1"],
                "val_law_f1": val_m["law_f1"],
                "val_r10": val_m["recall@10"],
                "val_r20": val_m["recall@20"],
                "val_r100": val_m["recall@100"],
                "val_law_r100": val_m["law_recall@100"],
            }
        )

        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_k = val_k
            best_name = name
            best_model = model

    print(f"\n{'=' * 70}")
    print("SUMMARY TABLE (laws_de.csv | German-Translated val.csv)")
    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n>>> Best on val_de: {best_name} | top_k={best_k} | Macro F1={best_val_f1:.4f}")

    assert best_model is not None
    print(f"\nScoring test.csv (German-translated, {len(test_df)} queries) with {best_name} ...")
    test_ranked = best_model.search(test_queries_de, test_qids, citations, top_n=TOP_N_CANDIDATES)
    sub = pd.DataFrame(
        {
            "query_id": test_qids,
            "predicted_citations": [";".join(test_ranked[qid][:best_k]) for qid in test_qids],
        }
    )
    sub_path = Path("submission_bm25_de_laws.csv")
    sub.to_csv(sub_path, index=False)
    print(f"Saved {sub_path} with shape={sub.shape}")
    print(sub.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
