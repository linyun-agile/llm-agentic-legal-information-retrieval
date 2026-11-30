"""V1.5 Experiment: BGE-M3 Dense + Sparse + Hybrid using German-translated queries (queries_de.csv)
against the cached laws_de.csv BGE-M3 index on Colab L4.
"""

from __future__ import annotations

import os
import sys

os.chdir("/content")
sys.path.insert(0, "/content")

import numpy as np
import pandas as pd

from baseline_bge_m3_laws import (
    DATA_DIR,
    MODEL_PATH,
    QUERY_MAX_LEN,
    OfflineBGEM3,
    encode_or_load_laws,
    minmax_per_query,
    rrf_fusion,
    scores_to_ranked_dict,
)
from eval_metrics import evaluate_ranked_predictions, sweep_top_k


def main():
    laws_df = pd.read_csv(DATA_DIR / "laws_de.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    qde_df = pd.read_csv("/content/queries_de.csv")

    qde_map = dict(zip(qde_df["query_id"].astype(str), qde_df["query_de"].astype(str)))
    val_qids = val_df["query_id"].astype(str).tolist()
    test_qids = test_df["query_id"].astype(str).tolist()

    val_de_texts = [qde_map[qid] for qid in val_qids]
    test_de_texts = [qde_map[qid] for qid in test_qids]

    citations = laws_df["citation"].astype(str).tolist()
    law_citation_set = set(citations)

    encoder = OfflineBGEM3(MODEL_PATH)
    law_dense, law_sparse = encode_or_load_laws(encoder, laws_df)

    # Encode German queries
    val_de_dense_fp16, val_de_sparse = encoder.encode(
        val_de_texts, batch_size=8, max_length=QUERY_MAX_LEN
    )
    val_de_dense = val_de_dense_fp16.astype(np.float32)

    test_de_dense_fp16, test_de_sparse = encoder.encode(
        test_de_texts, batch_size=8, max_length=QUERY_MAX_LEN
    )
    test_de_dense = test_de_dense_fp16.astype(np.float32)

    # Also encode English queries to test EN+DE fusion
    val_en_dense_fp16, val_en_sparse = encoder.encode(
        val_df["query"].astype(str).tolist(), batch_size=8, max_length=QUERY_MAX_LEN
    )
    val_en_dense = val_en_dense_fp16.astype(np.float32)

    test_en_dense_fp16, test_en_sparse = encoder.encode(
        test_df["query"].astype(str).tolist(), batch_size=8, max_length=QUERY_MAX_LEN
    )
    test_en_dense = test_en_dense_fp16.astype(np.float32)

    # Score val
    vd_de = val_de_dense @ law_dense.T
    vs_de = (val_de_sparse @ law_sparse.T).toarray()
    vd_en = val_en_dense @ law_dense.T
    vs_en = (val_en_sparse @ law_sparse.T).toarray()

    val_dense_de_ranked = scores_to_ranked_dict(val_qids, vd_de, citations)
    val_sparse_de_ranked = scores_to_ranked_dict(val_qids, vs_de, citations)

    val_hyb_65_35 = 0.65 * minmax_per_query(vd_de) + 0.35 * minmax_per_query(vs_de)
    val_hyb_50_50 = 0.50 * minmax_per_query(vd_de) + 0.50 * minmax_per_query(vs_de)
    val_hyb_bilingual = (
        0.45 * minmax_per_query(vd_de)
        + 0.35 * minmax_per_query(vs_de)
        + 0.15 * minmax_per_query(vd_en)
        + 0.05 * minmax_per_query(vs_en)
    )

    candidates = {
        "DE Dense Only": val_dense_de_ranked,
        "DE Sparse Only": val_sparse_de_ranked,
        "DE Hybrid Linear (0.65D+0.35S)": scores_to_ranked_dict(val_qids, val_hyb_65_35, citations),
        "DE Hybrid Linear (0.50D+0.50S)": scores_to_ranked_dict(val_qids, val_hyb_50_50, citations),
        "DE Hybrid RRF (0.6D+0.4S)": rrf_fusion(val_dense_de_ranked, val_sparse_de_ranked),
        "EN+DE Bilingual Hybrid": scores_to_ranked_dict(val_qids, val_hyb_bilingual, citations),
    }

    best_name, best_k, best_f1 = None, 20, -1.0
    for name, ranked in candidates.items():
        k_opt, m = sweep_top_k(val_df, ranked, law_citation_set=law_citation_set, name=name)
        evaluate_ranked_predictions(
            val_df, ranked, top_k=k_opt, law_citation_set=law_citation_set, name=name
        )
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_k = k_opt
            best_name = name

    print(f"\n>>> Best on val_de: {best_name} | top_k={best_k} | Macro F1={best_f1:.4f}")

    # Score test with winning strategy
    td_de = test_de_dense @ law_dense.T
    ts_de = (test_de_sparse @ law_sparse.T).toarray()
    td_en = test_en_dense @ law_dense.T
    ts_en = (test_en_sparse @ law_sparse.T).toarray()

    if best_name == "DE Dense Only":
        final_test = scores_to_ranked_dict(test_qids, td_de, citations)
    elif best_name == "DE Sparse Only":
        final_test = scores_to_ranked_dict(test_qids, ts_de, citations)
    elif best_name == "DE Hybrid Linear (0.65D+0.35S)":
        mat = 0.65 * minmax_per_query(td_de) + 0.35 * minmax_per_query(ts_de)
        final_test = scores_to_ranked_dict(test_qids, mat, citations)
    elif best_name == "DE Hybrid Linear (0.50D+0.50S)":
        mat = 0.50 * minmax_per_query(td_de) + 0.50 * minmax_per_query(ts_de)
        final_test = scores_to_ranked_dict(test_qids, mat, citations)
    elif best_name == "DE Hybrid RRF (0.6D+0.4S)":
        final_test = rrf_fusion(
            scores_to_ranked_dict(test_qids, td_de, citations),
            scores_to_ranked_dict(test_qids, ts_de, citations),
        )
    else:
        mat = (
            0.45 * minmax_per_query(td_de)
            + 0.35 * minmax_per_query(ts_de)
            + 0.15 * minmax_per_query(td_en)
            + 0.05 * minmax_per_query(ts_en)
        )
        final_test = scores_to_ranked_dict(test_qids, mat, citations)

    sub = pd.DataFrame(
        {
            "query_id": test_qids,
            "predicted_citations": [";".join(final_test[qid][:best_k]) for qid in test_qids],
        }
    )
    out_path = "/content/submission_bge_m3_de_laws.csv"
    sub.to_csv(out_path, index=False)
    print(f"Saved {out_path} shape={sub.shape}")
    print(sub.head(3))


if __name__ == "__main__":
    main()
