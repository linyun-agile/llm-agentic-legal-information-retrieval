"""V1 Baseline: BGE-M3 Dense + Sparse + Hybrid retrieval over laws_de.csv.

Pure PyTorch + Transformers implementation (100% offline-compatible on Kaggle GPU,
no FlagEmbedding pip install required). Automatically uses mounted Kaggle dataset
`masterstar/bge-m3` when offline, or downloads `BAAI/bge-m3` when online.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from eval_metrics import evaluate_ranked_predictions, sweep_top_k


def resolve_data_dir() -> Path:
    candidates = [
        Path("/kaggle/input/llm-agentic-legal-information-retrieval"),
        Path("/kaggle/input/competitions/llm-agentic-legal-information-retrieval"),
        Path("data"),
    ]
    for p in candidates:
        if (p / "laws_de.csv").exists():
            return p
    raise FileNotFoundError(f"Could not find laws_de.csv in {[str(c) for c in candidates]}")


def resolve_model_path() -> str:
    candidates = [
        Path("/kaggle/input/bge-m3"),
        Path("/kaggle/input/datasets/masterstar/bge-m3"),
        Path("/kaggle/input/masterstar-bge-m3"),
    ]
    for p in candidates:
        if (p / "config.json").exists():
            return str(p)
    return "BAAI/bge-m3"


DATA_DIR = resolve_data_dir()
MODEL_PATH = resolve_model_path()
CACHE_DIR = Path("cache_bge_m3")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

def auto_batch_size() -> int:
    if not torch.cuda.is_available():
        return 32
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if vram_gb >= 35:
        return 256
    if vram_gb >= 20:
        return 128
    return 64


DOC_BATCH_SIZE = auto_batch_size()
DOC_MAX_LEN = 256
QUERY_MAX_LEN = 1024
TOP_N_CANDIDATES = 100


class OfflineBGEM3:
    """Exact Dense + Sparse encoder for BAAI/bge-m3 using pure transformers + PyTorch."""

    def __init__(self, model_path: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.dtype = torch.float32
        print(f"Loading BGE-M3 from {model_path} on {self.device} ({self.dtype}) ...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path, torch_dtype=self.dtype)
        self.model.to(self.device).eval()

        self.vocab_size = self.model.config.vocab_size
        self.sparse_linear = nn.Linear(self.model.config.hidden_size, 1)
        sparse_ckpt = Path(model_path) / "sparse_linear.pt"
        if not sparse_ckpt.exists():
            from huggingface_hub import hf_hub_download

            sparse_ckpt = Path(hf_hub_download(repo_id=model_path, filename="sparse_linear.pt"))
        state = torch.load(sparse_ckpt, map_location="cpu", weights_only=True)
        self.sparse_linear.load_state_dict(state)
        self.sparse_linear.to(device=self.device, dtype=self.dtype).eval()

        self.unused_ids = {
            tid
            for tid in (
                self.tokenizer.cls_token_id,
                self.tokenizer.eos_token_id,
                self.tokenizer.pad_token_id,
                self.tokenizer.unk_token_id,
            )
            if tid is not None
        }

    @torch.inference_mode()
    def encode(
        self,
        texts: list[str],
        batch_size: int = 64,
        max_length: int = 256,
        show_progress: bool = False,
    ) -> tuple[np.ndarray, sp.csr_matrix]:
        # Sort by length for faster padded batches, then unsort at the end
        order = np.argsort([len(t) for t in texts])
        sorted_texts = [texts[i] for i in order]

        n = len(sorted_texts)
        dense_sorted = np.empty((n, self.model.config.hidden_size), dtype=np.float16)
        sparse_rows_sorted: list[dict[int, float]] = [None] * n  # type: ignore[list-item]

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_texts = sorted_texts[start:end]
            enc = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)

            hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

            # 1. Dense: CLS pooling + L2 normalize
            dense = F.normalize(hidden[:, 0].float(), p=2, dim=-1)
            dense_sorted[start:end] = dense.cpu().numpy().astype(np.float16)

            # 2. Sparse: ReLU(sparse_linear(hidden)) masked by attention_mask, max per token_id
            weights = torch.relu(self.sparse_linear(hidden)).squeeze(-1).float()
            weights = weights * attention_mask.float()

            ids_np = input_ids.cpu().numpy()
            w_np = weights.cpu().numpy()
            for bi in range(end - start):
                row_dict: dict[int, float] = {}
                for tid, w in zip(ids_np[bi], w_np[bi]):
                    if w > 0.0:
                        tid_int = int(tid)
                        if tid_int not in self.unused_ids:
                            prev = row_dict.get(tid_int, 0.0)
                            if w > prev:
                                row_dict[tid_int] = float(w)
                sparse_rows_sorted[start + bi] = row_dict

            if show_progress and (end % 20000 < batch_size or end == n):
                print(f"  Encoded {end:,} / {n:,} texts ...")

        # Unsort back to original order
        inv_order = np.empty(n, dtype=np.int64)
        inv_order[order] = np.arange(n)
        dense_orig = dense_sorted[inv_order]

        indptr = [0]
        indices = []
        data = []
        for idx in inv_order:
            for tid, w in sparse_rows_sorted[idx].items():
                indices.append(tid)
                data.append(w)
            indptr.append(len(indices))

        sparse_csr = sp.csr_matrix(
            (
                np.asarray(data, dtype=np.float32),
                np.asarray(indices, dtype=np.int32),
                np.asarray(indptr, dtype=np.int64),
            ),
            shape=(n, self.vocab_size),
        )
        return dense_orig, sparse_csr


def build_law_texts(laws_df: pd.DataFrame) -> list[str]:
    citations = laws_df["citation"].fillna("").astype(str).tolist()
    titles = laws_df["title"].fillna("").astype(str).tolist()
    texts = laws_df["text"].fillna("").astype(str).tolist()
    return [f"{c} | {t}\n{txt}" for c, t, txt in zip(citations, titles, texts)]


def encode_or_load_laws(
    encoder: OfflineBGEM3,
    laws_df: pd.DataFrame,
) -> tuple[np.ndarray, sp.csr_matrix]:
    dense_path = CACHE_DIR / "laws_dense_fp16.npy"
    sparse_path = CACHE_DIR / "laws_sparse.npz"

    if dense_path.exists() and sparse_path.exists():
        print(f"Loading cached law embeddings from {CACHE_DIR} ...")
        dense = np.load(dense_path).astype(np.float32)
        sparse = sp.load_npz(sparse_path)
        assert dense.shape[0] == len(laws_df) and sparse.shape[0] == len(laws_df)
        return dense, sparse

    print(f"Encoding {len(laws_df):,} law articles (Dense + Sparse) ...")
    texts = build_law_texts(laws_df)
    dense_fp16, sparse_csr = encoder.encode(
        texts,
        batch_size=DOC_BATCH_SIZE,
        max_length=DOC_MAX_LEN,
        show_progress=True,
    )
    np.save(dense_path, dense_fp16)
    sp.save_npz(sparse_path, sparse_csr)
    print(f"Saved cache: {dense_path} {dense_fp16.shape}, {sparse_path} nnz={sparse_csr.nnz:,}")
    return dense_fp16.astype(np.float32), sparse_csr


def scores_to_ranked_dict(
    query_ids: list[str],
    score_matrix: np.ndarray,
    citations: list[str],
    top_n: int = TOP_N_CANDIDATES,
) -> dict[str, list[str]]:
    ranked = {}
    for i, qid in enumerate(query_ids):
        row = score_matrix[i]
        idx = np.argpartition(row, -top_n)[-top_n:]
        idx = idx[np.argsort(row[idx])[::-1]]
        ranked[str(qid)] = [citations[j] for j in idx]
    return ranked


def minmax_per_query(mat: np.ndarray) -> np.ndarray:
    lo = mat.min(axis=1, keepdims=True)
    hi = mat.max(axis=1, keepdims=True)
    return (mat - lo) / np.maximum(hi - lo, 1e-8)


def rrf_fusion(
    dense_ranked: dict[str, list[str]],
    sparse_ranked: dict[str, list[str]],
    k_rrf: int = 60,
    w_dense: float = 0.6,
    w_sparse: float = 0.4,
) -> dict[str, list[str]]:
    fused = {}
    for qid in dense_ranked:
        scores: dict[str, float] = {}
        for rank, cid in enumerate(dense_ranked[qid], start=1):
            scores[cid] = scores.get(cid, 0.0) + w_dense / (k_rrf + rank)
        for rank, cid in enumerate(sparse_ranked[qid], start=1):
            scores[cid] = scores.get(cid, 0.0) + w_sparse / (k_rrf + rank)
        fused[qid] = [cid for cid, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]
    return fused


def main():
    print(f"DATA_DIR={DATA_DIR} | MODEL_PATH={MODEL_PATH}")
    laws_df = pd.read_csv(DATA_DIR / "laws_de.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    citations = laws_df["citation"].astype(str).tolist()
    law_citation_set = set(citations)

    encoder = OfflineBGEM3(MODEL_PATH)

    # 1. Encode or load laws_de.csv
    law_dense, law_sparse = encode_or_load_laws(encoder, laws_df)

    # 2. Encode val.csv & test.csv queries
    val_qids = val_df["query_id"].astype(str).tolist()
    val_dense_fp16, val_sparse = encoder.encode(
        val_df["query"].astype(str).tolist(), batch_size=8, max_length=QUERY_MAX_LEN
    )
    val_dense = val_dense_fp16.astype(np.float32)

    test_qids = test_df["query_id"].astype(str).tolist()
    test_dense_fp16, test_sparse = encoder.encode(
        test_df["query"].astype(str).tolist(), batch_size=8, max_length=QUERY_MAX_LEN
    )
    test_dense = test_dense_fp16.astype(np.float32)

    # 3. Compute Dense & Sparse similarity matrices on val
    print("\nScoring val.csv against laws_de.csv ...")
    val_dense_scores = val_dense @ law_dense.T
    val_sparse_scores = (val_sparse @ law_sparse.T).toarray()

    val_dense_ranked = scores_to_ranked_dict(val_qids, val_dense_scores, citations)
    val_sparse_ranked = scores_to_ranked_dict(val_qids, val_sparse_scores, citations)

    val_hybrid_linear = 0.65 * minmax_per_query(val_dense_scores) + 0.35 * minmax_per_query(
        val_sparse_scores
    )
    val_hybrid_linear_ranked = scores_to_ranked_dict(val_qids, val_hybrid_linear, citations)
    val_hybrid_rrf_ranked = rrf_fusion(val_dense_ranked, val_sparse_ranked)

    # 4. Evaluate all 4 methods on val.csv
    candidates = {
        "Dense Only": val_dense_ranked,
        "Sparse Only": val_sparse_ranked,
        "Hybrid Linear (0.65D + 0.35S)": val_hybrid_linear_ranked,
        "Hybrid RRF (0.6D + 0.4S)": val_hybrid_rrf_ranked,
    }

    best_name, best_k, best_f1 = None, 15, -1.0
    for name, ranked in candidates.items():
        k_opt, m = sweep_top_k(val_df, ranked, law_citation_set=law_citation_set, name=name)
        evaluate_ranked_predictions(
            val_df, ranked, top_k=k_opt, law_citation_set=law_citation_set, name=name
        )
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_k = k_opt
            best_name = name

    print(f"\n>>> Best on val.csv: {best_name} | top_k={best_k} | Macro F1={best_f1:.4f}")

    # 5. Generate submission on test.csv using the winning strategy
    print("\nScoring test.csv against laws_de.csv ...")
    test_dense_scores = test_dense @ law_dense.T
    test_sparse_scores = (test_sparse @ law_sparse.T).toarray()

    test_dense_ranked = scores_to_ranked_dict(test_qids, test_dense_scores, citations)
    test_sparse_ranked = scores_to_ranked_dict(test_qids, test_sparse_scores, citations)

    if best_name == "Dense Only":
        final_test_ranked = test_dense_ranked
    elif best_name == "Sparse Only":
        final_test_ranked = test_sparse_ranked
    elif best_name.startswith("Hybrid Linear"):
        test_hybrid = 0.65 * minmax_per_query(test_dense_scores) + 0.35 * minmax_per_query(
            test_sparse_scores
        )
        final_test_ranked = scores_to_ranked_dict(test_qids, test_hybrid, citations)
    else:
        final_test_ranked = rrf_fusion(test_dense_ranked, test_sparse_ranked)

    sub = pd.DataFrame(
        {
            "query_id": test_qids,
            "predicted_citations": [";".join(final_test_ranked[qid][:best_k]) for qid in test_qids],
        }
    )
    sub.to_csv("submission.csv", index=False)
    sub.to_csv("submission_bge_m3_laws.csv", index=False)
    print(f"\nSaved submission.csv and submission_bge_m3_laws.csv with shape={sub.shape}")
    print(sub.head(3))


if __name__ == "__main__":
    main()
