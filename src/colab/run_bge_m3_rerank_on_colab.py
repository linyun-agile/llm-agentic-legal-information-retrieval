"""V2 Experiment: BGE-M3 EN+DE Bilingual Hybrid (Top-150) + BAAI/bge-reranker-v2-m3
Cross-Encoder Reranking & Dynamic Thresholding on laws_de.csv (Colab L4 GPU).
"""

from __future__ import annotations

import os
import sys

os.chdir("/content")
sys.path.insert(0, "/content")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from baseline_bge_m3_laws import (
    DATA_DIR,
    MODEL_PATH,
    QUERY_MAX_LEN,
    OfflineBGEM3,
    build_law_texts,
    encode_or_load_laws,
    minmax_per_query,
)
from eval_metrics import evaluate_ranked_predictions, parse_citations, prf1, sweep_top_k

RERANKER_NAME = "BAAI/bge-reranker-v2-m3"
CANDIDATE_K = 150
RERANK_BATCH_SIZE = 64
RERANK_MAX_LEN = 1024


class CrossEncoderReranker:
    def __init__(self, model_name: str = RERANKER_NAME):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.dtype = torch.float32
        print(f"Loading Reranker {model_name} on {self.device} ({self.dtype}) ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, dtype=self.dtype
        )
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def score_pairs(self, pairs: list[tuple[str, str]], batch_size: int = RERANK_BATCH_SIZE) -> np.ndarray:
        scores = np.empty(len(pairs), dtype=np.float32)
        for start in range(0, len(pairs), batch_size):
            end = min(start + batch_size, len(pairs))
            batch = pairs[start:end]
            enc = self.tokenizer(
                [q for q, _ in batch],
                [d for _, d in batch],
                padding=True,
                truncation=True,
                max_length=RERANK_MAX_LEN,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            logits = self.model(**enc).logits.squeeze(-1).float()
            scores[start:end] = logits.cpu().numpy()
        return scores


def retrieve_top_candidates(
    qids: list[str],
    score_mat: np.ndarray,
    citations: list[str],
    law_texts: list[str],
    top_n: int = CANDIDATE_K,
):
    cand_cits = {}
    cand_texts = {}
    cand_ret_scores = {}
    for i, qid in enumerate(qids):
        row = score_mat[i]
        idx = np.argpartition(row, -top_n)[-top_n:]
        idx = idx[np.argsort(row[idx])[::-1]]
        cand_cits[qid] = [citations[j] for j in idx]
        cand_texts[qid] = [law_texts[j] for j in idx]
        cand_ret_scores[qid] = row[idx].astype(np.float32)
    return cand_cits, cand_texts, cand_ret_scores


def rerank_split(
    reranker: CrossEncoderReranker,
    qids: list[str],
    query_texts: list[str],
    cand_cits: dict[str, list[str]],
    cand_texts: dict[str, list[str]],
    cand_ret_scores: dict[str, np.ndarray],
):
    pairs = []
    offsets = []
    for qid, qtxt in zip(qids, query_texts):
        start = len(pairs)
        for dtxt in cand_texts[qid]:
            pairs.append((qtxt, dtxt))
        offsets.append((qid, start, len(pairs)))

    print(f"Reranking {len(pairs):,} (query, law) pairs for {len(qids)} queries ...")
    all_logits = reranker.score_pairs(pairs)
    all_probs = 1.0 / (1.0 + np.exp(-np.clip(all_logits, -30, 30)))

    rerank_only_ranked = {}
    rerank_probs_map = {}
    blend_ranked = {}

    for qid, start, end in offsets:
        cits = cand_cits[qid]
        logits = all_logits[start:end]
        probs = all_probs[start:end]
        ret = cand_ret_scores[qid]

        order = np.argsort(logits)[::-1]
        rerank_only_ranked[qid] = [cits[j] for j in order]
        rerank_probs_map[qid] = [(cits[j], float(probs[j])) for j in order]

        # Min-max blend of reranker logits + retriever score
        r_norm = (logits - logits.min()) / max(float(logits.max() - logits.min()), 1e-8)
        ret_norm = (ret - ret.min()) / max(float(ret.max() - ret.min()), 1e-8)
        blended = 0.75 * r_norm + 0.25 * ret_norm
        b_order = np.argsort(blended)[::-1]
        blend_ranked[qid] = [cits[j] for j in b_order]

    return rerank_only_ranked, blend_ranked, rerank_probs_map


def sweep_prob_threshold(
    gold_df: pd.DataFrame,
    rerank_probs_map: dict[str, list[tuple[str, float]]],
    law_citation_set: set[str],
    thresholds: tuple[float, ...] = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50),
    min_k: int = 3,
    max_k: int = 35,
):
    print("\n=== Dynamic Probability Threshold Sweep (Reranker) ===")
    best_t, best_f1 = thresholds[0], -1.0
    for t in thresholds:
        all_p, all_r, all_f1, law_f1, avg_k = [], [], [], [], []
        for row in gold_df.itertuples(index=False):
            qid = str(row.query_id)
            gold = set(parse_citations(row.gold_citations))
            items = rerank_probs_map[qid]
            selected = [c for c, p in items if p >= t][:max_k]
            if len(selected) < min_k:
                selected = [c for c, _ in items[:min_k]]
            avg_k.append(len(selected))
            p, r, f1 = prf1(set(selected), gold)
            _, _, lf1 = prf1(set(selected) & law_citation_set, gold & law_citation_set)
            all_p.append(p)
            all_r.append(r)
            all_f1.append(f1)
            law_f1.append(lf1)
        mf1 = float(np.mean(all_f1))
        print(
            f"  t={t:.2f} | avg_K={np.mean(avg_k):4.1f} | Macro F1={mf1:.4f} "
            f"(P={np.mean(all_p):.4f}, R={np.mean(all_r):.4f}) | law_F1={np.mean(law_f1):.4f}"
        )
        if mf1 > best_f1:
            best_f1 = mf1
            best_t = t
    return best_t, best_f1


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
    law_texts = build_law_texts(laws_df)
    law_citation_set = set(citations)

    # 1. Stage-1 Retrieval (reuse cached BGE-M3 law vectors)
    encoder = OfflineBGEM3(MODEL_PATH)
    law_dense, law_sparse = encode_or_load_laws(encoder, laws_df)

    val_de_d, val_de_s = encoder.encode(val_de_texts, batch_size=8, max_length=QUERY_MAX_LEN)
    val_en_d, val_en_s = encoder.encode(val_df["query"].astype(str).tolist(), batch_size=8, max_length=QUERY_MAX_LEN)
    test_de_d, test_de_s = encoder.encode(test_de_texts, batch_size=8, max_length=QUERY_MAX_LEN)
    test_en_d, test_en_s = encoder.encode(test_df["query"].astype(str).tolist(), batch_size=8, max_length=QUERY_MAX_LEN)

    val_scores = (
        0.45 * minmax_per_query(val_de_d.astype(np.float32) @ law_dense.T)
        + 0.35 * minmax_per_query((val_de_s @ law_sparse.T).toarray())
        + 0.15 * minmax_per_query(val_en_d.astype(np.float32) @ law_dense.T)
        + 0.05 * minmax_per_query((val_en_s @ law_sparse.T).toarray())
    )
    test_scores = (
        0.45 * minmax_per_query(test_de_d.astype(np.float32) @ law_dense.T)
        + 0.35 * minmax_per_query((test_de_s @ law_sparse.T).toarray())
        + 0.15 * minmax_per_query(test_en_d.astype(np.float32) @ law_dense.T)
        + 0.05 * minmax_per_query((test_en_s @ law_sparse.T).toarray())
    )

    val_cits, val_texts, val_ret = retrieve_top_candidates(val_qids, val_scores, citations, law_texts)
    test_cits, test_texts, test_ret = retrieve_top_candidates(test_qids, test_scores, citations, law_texts)

    # Free BGE-M3 VRAM before loading reranker
    del encoder, law_dense, law_sparse
    torch.cuda.empty_cache()

    # 2. Stage-2 Cross-Encoder Reranking
    reranker = CrossEncoderReranker(RERANKER_NAME)
    val_rr, val_blend, val_probs = rerank_split(
        reranker, val_qids, val_de_texts, val_cits, val_texts, val_ret
    )
    test_rr, test_blend, test_probs = rerank_split(
        reranker, test_qids, test_de_texts, test_cits, test_texts, test_ret
    )

    # 3. Evaluate on val.csv
    k_rr, m_rr = sweep_top_k(val_df, val_rr, law_citation_set=law_citation_set, name="Reranker Only (bge-reranker-v2-m3)")
    evaluate_ranked_predictions(val_df, val_rr, top_k=k_rr, law_citation_set=law_citation_set, name="Reranker Only")

    k_bl, m_bl = sweep_top_k(val_df, val_blend, law_citation_set=law_citation_set, name="Reranker+Retriever Blend (0.75/0.25)")
    evaluate_ranked_predictions(val_df, val_blend, top_k=k_bl, law_citation_set=law_citation_set, name="Reranker+Retriever Blend")

    best_t, f1_t = sweep_prob_threshold(val_df, val_probs, law_citation_set)

    # 4. Pick best strategy and write test submission
    options = [
        ("rerank_only", m_rr["macro_f1"], k_rr),
        ("blend", m_bl["macro_f1"], k_bl),
        ("dynamic_thresh", f1_t, best_t),
    ]
    winner, win_f1, win_param = max(options, key=lambda x: x[1])
    print(f"\n>>> Winner on val.csv: {winner} (param={win_param}) | Macro F1={win_f1:.4f}")

    preds = []
    for qid in test_qids:
        if winner == "rerank_only":
            sel = test_rr[qid][: int(win_param)]
        elif winner == "blend":
            sel = test_blend[qid][: int(win_param)]
        else:
            items = test_probs[qid]
            sel = [c for c, p in items if p >= float(win_param)][:35]
            if len(sel) < 3:
                sel = [c for c, _ in items[:3]]
        preds.append(";".join(sel))

    sub = pd.DataFrame({"query_id": test_qids, "predicted_citations": preds})
    out_path = "/content/submission_bge_m3_rerank_laws.csv"
    sub.to_csv(out_path, index=False)
    avg_len = np.mean([len(p.split(";")) for p in preds])
    print(f"Saved {out_path} shape={sub.shape} | avg predicted citations={avg_len:.1f}")
    print(sub.head(3))


if __name__ == "__main__":
    main()
