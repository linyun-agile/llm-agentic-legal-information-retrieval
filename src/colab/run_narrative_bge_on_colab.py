"""Encode decision-level narrative corpus with BGE-M3 and retrieve Top-100 similar decisions.

Designed for Colab (L4/T4/A100) with Google Drive caching, matching V5 conventions.

Pipeline:
1. Load `court_narratives_v1.csv.gz` (122,734 decisions with concatenated E. A/B/C... narratives).
   Falls back to Drive cache, or builds it on-the-fly from `data/court_considerations.csv`.
2. Encode all 122,734 narrative texts with `BAAI/bge-m3` (`OfflineBGEM3`, Dense + Sparse,
   `max_length=512`, `bf16`), caching embeddings to Google Drive.
3. Encode queries:
   - `val` (10) & `test` (40) from `queries_multilingual.csv` (DE / FR / IT -> language-matched scoring)
   - `train` (1,139) from `data/train.csv` (native DE -> full-corpus multilingual scoring)
4. Retrieve Top-100 decisions per query for BOTH `dense_top100` and `hybrid_top100`
   (`0.65 * dense_norm + 0.35 * sparse_norm`), and save to `narrative_top100_decisions.json.gz`.

Usage on Colab:
  !python run_narrative_bge_on_colab.py
"""

from __future__ import annotations

import argparse
import csv
import gc
import gzip
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

csv.field_size_limit(sys.maxsize)

if Path("/content/data/laws_de.csv").exists():
    os.chdir("/content")
    if "/content" not in sys.path:
        sys.path.insert(0, "/content")

import numpy as np
import scipy.sparse as sp
import torch

from baseline_bge_m3_laws import (
    MODEL_PATH,
    QUERY_MAX_LEN,
    OfflineBGEM3,
)

DRIVE_ROOT = Path("/content/drive/MyDrive/Kaggle_Legal_IR_AgentEval")
DRIVE_INDEX_DIR = DRIVE_ROOT / "indexes"
DRIVE_EMB_NARR = DRIVE_ROOT / "embeddings" / "court_narratives_v1_bge_m3"
DRIVE_OUT = DRIVE_ROOT / "outputs"

LANGS = ("de", "fr", "it")


def auto_narrative_batch_size(max_len: int = 512) -> int:
    if not torch.cuda.is_available():
        return 16
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if max_len >= 512:
        if vram_gb >= 38:
            return 128
        if vram_gb >= 20:
            return 64
        return 32
    if vram_gb >= 20:
        return 128
    return 64


def ensure_narrative_corpus(local_path: Path) -> Path:
    if local_path.exists():
        return local_path
    drive_path = DRIVE_INDEX_DIR / local_path.name
    if drive_path.exists():
        print(f"Copying {drive_path} -> {local_path} ...")
        shutil.copy2(drive_path, local_path)
        return local_path
    raise FileNotFoundError(
        f"Missing {local_path} (and {drive_path}). "
        "Please upload `court_narratives_v1.csv.gz` or run `python build_narrative_corpus.py` first."
    )


def load_narratives(path: Path) -> tuple[list[str], list[str], list[str], list[int]]:
    dec_ids: list[str] = []
    langs: list[str] = []
    texts: list[str] = []
    n_stats: list[int] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            dec_ids.append(r["decision_id"])
            langs.append(r["lang"])
            texts.append(r["narrative_text"])
            n_stats.append(int(r["n_statutes"]))
    return dec_ids, langs, texts, n_stats


def encode_or_load_narratives(
    encoder: OfflineBGEM3,
    dec_ids: list[str],
    langs: list[str],
    texts: list[str],
    cache_dir: Path,
    max_len: int,
    batch_size: int,
) -> tuple[np.ndarray, sp.csr_matrix]:
    dense_path = cache_dir / f"narrative_dense_len{max_len}.npy"
    sparse_path = cache_dir / f"narrative_sparse_len{max_len}.npz"
    meta_path = cache_dir / f"narrative_meta_len{max_len}.json"

    if dense_path.exists() and sparse_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("n_docs") == len(dec_ids):
            print(f"Loading cached narrative embeddings from {cache_dir} ...")
            dense = np.load(dense_path)
            sparse = sp.load_npz(sparse_path).tocsr()
            return dense, sparse

    t0 = time.time()
    print(
        f"Encoding {len(texts):,} decision narratives with BGE-M3 "
        f"(max_length={max_len}, batch_size={batch_size}) ..."
    )
    dense, sparse = encoder.encode(
        texts,
        batch_size=batch_size,
        max_length=max_len,
        show_progress=True,
    )
    print(f"Encoded {len(texts):,} narratives in {time.time() - t0:.1f}s.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(dense_path, dense)
    sp.save_npz(sparse_path, sparse)
    meta_path.write_text(
        json.dumps(
            {
                "n_docs": len(dec_ids),
                "max_len": max_len,
                "model": MODEL_PATH,
                "langs": {l: sum(1 for x in langs if x == l) for l in LANGS},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Cached narrative embeddings to {cache_dir}")
    return dense, sparse


def topk_from_scores(
    dense_row: np.ndarray,
    sparse_row: np.ndarray,
    dec_ids: list[str],
    langs: list[str],
    top_k: int = 100,
    hybrid_dense_w: float = 0.65,
) -> dict[str, list[list[Any]]]:
    n = dense_row.shape[0]
    k = min(top_k, n)

    # Dense Top-K
    d_idx = np.argpartition(-dense_row, k - 1)[:k]
    d_idx = d_idx[np.argsort(-dense_row[d_idx])]
    dense_top = [
        [dec_ids[i], round(float(dense_row[i]), 6), round(float(sparse_row[i]), 6), langs[i]]
        for i in d_idx
    ]

    # Hybrid Top-K: per-query min-max normalization (matches baseline_bge_m3_laws.py)
    d_min, d_max = float(dense_row.min()), float(dense_row.max())
    s_min, s_max = float(sparse_row.min()), float(sparse_row.max())
    d_norm = (dense_row - d_min) / (d_max - d_min + 1e-8)
    s_norm = (sparse_row - s_min) / (s_max - s_min + 1e-8)
    hyb = hybrid_dense_w * d_norm + (1.0 - hybrid_dense_w) * s_norm

    h_idx = np.argpartition(-hyb, k - 1)[:k]
    h_idx = h_idx[np.argsort(-hyb[h_idx])]
    hybrid_top = [
        [
            dec_ids[i],
            round(float(hyb[i]), 6),
            round(float(dense_row[i]), 6),
            round(float(sparse_row[i]), 6),
            langs[i],
        ]
        for i in h_idx
    ]
    return {"dense_top100": dense_top, "hybrid_top100": hybrid_top}


def retrieve_multilingual_split(
    encoder: OfflineBGEM3,
    rows: list[dict[str, str]],
    doc_dense_f32: np.ndarray,
    doc_sparse: sp.csr_matrix,
    dec_ids: list[str],
    doc_langs: list[str],
    lang_indices: dict[str, np.ndarray],
    top_k: int = 100,
    query_batch_size: int = 32,
) -> dict[str, dict[str, list[list[Any]]]]:
    """Language-matched scoring: query_de -> de docs, query_fr -> fr docs, query_it -> it docs."""
    n_q = len(rows)
    n_d = len(dec_ids)
    qids = [r["query_id"] for r in rows]

    q_embs: dict[str, tuple[np.ndarray, sp.csr_matrix]] = {}
    for lang in LANGS:
        texts = [r[f"query_{lang}"] for r in rows]
        qd, qs = encoder.encode(texts, batch_size=query_batch_size, max_length=QUERY_MAX_LEN)
        q_embs[lang] = (qd.astype(np.float32), qs)

    dense_mat = np.full((n_q, n_d), -1e9, dtype=np.float32)
    sparse_mat = np.zeros((n_q, n_d), dtype=np.float32)

    for lang in LANGS:
        idx = lang_indices[lang]
        if len(idx) == 0:
            continue
        qd, qs = q_embs[lang]
        dense_mat[:, idx] = qd @ doc_dense_f32[idx].T
        sparse_mat[:, idx] = (qs @ doc_sparse[idx].T).toarray().astype(np.float32)

    out: dict[str, dict[str, list[list[Any]]]] = {}
    for qi, qid in enumerate(qids):
        out[qid] = topk_from_scores(dense_mat[qi], sparse_mat[qi], dec_ids, doc_langs, top_k=top_k)
    return out


def retrieve_monolingual_split(
    encoder: OfflineBGEM3,
    rows: list[dict[str, str]],
    doc_dense_f32: np.ndarray,
    doc_sparse: sp.csr_matrix,
    dec_ids: list[str],
    doc_langs: list[str],
    top_k: int = 100,
    query_batch_size: int = 32,
    score_chunk_size: int = 128,
) -> dict[str, dict[str, list[list[Any]]]]:
    """Score native-language train queries against the full narrative corpus in memory-safe chunks."""
    qids = [r["query_id"] for r in rows]
    texts = [r["query"] for r in rows]
    print(f"Encoding {len(texts):,} train queries ...")
    qd, qs = encoder.encode(
        texts,
        batch_size=query_batch_size,
        max_length=QUERY_MAX_LEN,
        show_progress=True,
    )
    qd_f32 = qd.astype(np.float32)

    out: dict[str, dict[str, list[list[Any]]]] = {}
    t0 = time.time()
    n_q = len(qids)
    for start in range(0, n_q, score_chunk_size):
        end = min(start + score_chunk_size, n_q)
        d_chunk = qd_f32[start:end] @ doc_dense_f32.T
        s_chunk = (qs[start:end] @ doc_sparse.T).toarray().astype(np.float32)
        for local_i, qi in enumerate(range(start, end)):
            out[qids[qi]] = topk_from_scores(
                d_chunk[local_i], s_chunk[local_i], dec_ids, doc_langs, top_k=top_k
            )
        if end % 256 == 0 or end == n_q:
            print(f"  Scored {end:,} / {n_q:,} train queries ({time.time() - t0:.1f}s)")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="BGE-M3 narrative decision retrieval on Colab")
    parser.add_argument(
        "--narratives-gz", type=Path, default=Path("court_narratives_v1.csv.gz")
    )
    parser.add_argument(
        "--multilingual-queries", type=Path, default=Path("queries_multilingual.csv")
    )
    parser.add_argument("--train-csv", type=Path, default=Path("data/train.csv"))
    parser.add_argument(
        "--out", type=Path, default=Path("narrative_top100_decisions.json.gz")
    )
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args()

    t_start = time.time()
    narr_path = ensure_narrative_corpus(args.narratives_gz)
    dec_ids, doc_langs, texts, _ = load_narratives(narr_path)
    print(f"Loaded {len(dec_ids):,} decision narratives from {narr_path}")

    if args.cache_dir is not None:
        cache_dir = args.cache_dir
    elif DRIVE_ROOT.exists():
        cache_dir = DRIVE_EMB_NARR
    else:
        cache_dir = Path("cache_narrative_bge_m3")

    batch_size = auto_narrative_batch_size(args.max_len)
    encoder = OfflineBGEM3(MODEL_PATH)

    doc_dense, doc_sparse = encode_or_load_narratives(
        encoder=encoder,
        dec_ids=dec_ids,
        langs=doc_langs,
        texts=texts,
        cache_dir=cache_dir,
        max_len=args.max_len,
        batch_size=batch_size,
    )
    del texts
    gc.collect()

    doc_dense_f32 = doc_dense.astype(np.float32)
    del doc_dense
    gc.collect()

    lang_indices = {
        lang: np.array([i for i, l in enumerate(doc_langs) if l == lang], dtype=np.int64)
        for lang in LANGS
    }

    # Load val & test multilingual queries
    val_rows: list[dict[str, str]] = []
    test_rows: list[dict[str, str]] = []
    with args.multilingual_queries.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            qid = r["query_id"]
            if qid.startswith("val_"):
                val_rows.append(r)
            elif qid.startswith("test_"):
                test_rows.append(r)

    print(f"Retrieving Top-{args.top_k} decisions for val ({len(val_rows)}) & test ({len(test_rows)}) ...")
    val_res = retrieve_multilingual_split(
        encoder, val_rows, doc_dense_f32, doc_sparse, dec_ids, doc_langs, lang_indices, top_k=args.top_k
    )
    test_res = retrieve_multilingual_split(
        encoder, test_rows, doc_dense_f32, doc_sparse, dec_ids, doc_langs, lang_indices, top_k=args.top_k
    )

    train_res: dict[str, dict[str, list[list[Any]]]] = {}
    if not args.skip_train and args.train_csv.exists():
        with args.train_csv.open("r", encoding="utf-8") as f:
            train_rows = list(csv.DictReader(f))
        print(f"Retrieving Top-{args.top_k} decisions for train ({len(train_rows)}) ...")
        train_res = retrieve_monolingual_split(
            encoder, train_rows, doc_dense_f32, doc_sparse, dec_ids, doc_langs, top_k=args.top_k
        )

    payload = {
        "meta": {
            "model": MODEL_PATH,
            "max_len": args.max_len,
            "top_k": args.top_k,
            "n_narrative_decisions": len(dec_ids),
            "n_val": len(val_res),
            "n_test": len(test_res),
            "n_train": len(train_res),
        },
        "val": val_res,
        "test": test_res,
        "train": train_res,
    }

    with gzip.open(args.out, "wt", encoding="utf-8") as gz:
        json.dump(payload, gz)
    print(f"Saved {args.out} ({args.out.stat().st_size / (1024 * 1024):.2f} MB) in {time.time() - t_start:.1f}s.")

    if DRIVE_ROOT.exists():
        DRIVE_OUT.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.out, DRIVE_OUT / args.out.name)
        print(f"Copied to {DRIVE_OUT / args.out.name}")


if __name__ == "__main__":
    main()
