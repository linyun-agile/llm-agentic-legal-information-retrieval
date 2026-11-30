"""V4 Court Precedent Retrieval (96,465 Swiss Federal Supreme Court BGE Leading Cases)
with Google Drive Persistent Storage + Multilingual Statute-Link Graph + Unified Reranking.

Google Drive folder structure:
  /content/drive/MyDrive/Kaggle_Legal_IR_AgentEval/
    ├── data/
    │   ├── laws_de.csv
    │   ├── court_bge_96k.csv.gz
    │   ├── val.csv, test.csv, queries_de.csv
    ├── embeddings/
    │   └── court_bge_96k_bge_m3/
    │       ├── bge_dense_fp16.npy
    │       └── bge_sparse.npz
    └── outputs/
        ├── fusion_v3_candidates.json.gz
        ├── court_bge_v4_candidates.json.gz
        └── submission_v4_laws_and_court.csv
"""

from __future__ import annotations

import gc
import gzip
import json
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

if Path("/content/data/laws_de.csv").exists():
    os.chdir("/content")
    if "/content" not in sys.path:
        sys.path.insert(0, "/content")

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from baseline_bge_m3_laws import (
    DATA_DIR,
    MODEL_PATH,
    QUERY_MAX_LEN,
    OfflineBGEM3,
    minmax_per_query,
)
from baseline_bm25_laws import (
    BM25_B,
    BM25_K1,
    FastBM25,
    tokenize_word_and_char4,
)
from fuse_candidates_local import load_candidates, score_candidates_for_split
from fuse_laws_and_court_local import run_joint_evaluation_and_export

DRIVE_ROOT = Path("/content/drive/MyDrive/Kaggle_Legal_IR_AgentEval")
DRIVE_DATA = DRIVE_ROOT / "data"
DRIVE_EMB = DRIVE_ROOT / "embeddings" / "court_bge_96k_bge_m3"
DRIVE_OUT = DRIVE_ROOT / "outputs"

RERANKER_NAME = "BAAI/bge-reranker-v2-m3"
COURT_DOC_MAX_LEN = 512
BGE_TOP_N = 150
BM25_TOP_N = 100
STATUTE_TOP_N = 30
RERANK_BATCH_SIZE = 48
RERANK_MAX_LEN = 1024

COURT_CANDIDATES_OUT = Path("court_bge_v4_candidates.json.gz")
SUBMISSION_OUT = Path("submission_v4_laws_and_court.csv")

# Canonical Swiss law code aliases across German / French / Italian court decisions
CODE_ALIAS_TO_DE: dict[str, str] = {
    # German (identity)
    "BV": "BV", "ZGB": "ZGB", "OR": "OR", "StGB": "StGB", "StPO": "StPO",
    "ZPO": "ZPO", "SchKG": "SchKG", "IPRG": "IPRG", "IVG": "IVG", "UVG": "UVG",
    "AHVG": "AHVG", "SVG": "SVG", "KKG": "KKG", "PrHG": "PrHG", "MSchG": "MSchG",
    "UWG": "UWG", "URG": "URG", "BGG": "BGG", "ATSG": "ATSG", "VwVG": "VwVG",
    "IRSG": "IRSG", "PatG": "PatG", "GBV": "GBV", "JStPO": "JStPO", "JStG": "JStG",
    "ELG": "ELG", "KVG": "KVG", "AVIG": "AVIG", "BVG": "BVG", "DBG": "DBG",
    "StHG": "StHG", "LugÜ": "LugÜ", "EMRK": "EMRK",
    # French -> German
    "Cst": "BV", "CC": "ZGB", "CO": "OR", "CP": "StGB", "CPP": "StPO",
    "CPC": "ZPO", "LP": "SchKG", "LDIP": "IPRG", "LAI": "IVG", "LAA": "UVG",
    "LAVS": "AHVG", "LCR": "SVG", "LCC": "KKG", "LRFP": "PrHG", "LPM": "MSchG",
    "LCD": "UWG", "LDA": "URG", "LTF": "BGG", "LPGA": "ATSG", "PA": "VwVG",
    "EIMP": "IRSG", "LBI": "PatG", "ORF": "GBV", "LPC": "ELG", "LAMal": "KVG",
    "LACI": "AVIG", "LPP": "BVG", "LIFD": "DBG", "LHID": "StHG", "CL": "LugÜ",
    "CEDH": "EMRK",
    # Italian -> German
    "Cost": "BV", "LEF": "SchKG", "LDIP": "IPRG", "LAINF": "UVG", "LTF": "BGG",
}

# Match statute citations in DE/FR/IT court text, e.g. "Art. 221 Abs. 1 StPO", "art. 29 al. 2 Cst.", "art. 41 CO"
MULTILINGUAL_ART_RE = re.compile(
    r"\b[Aa]rt\.?\s*(\d+[a-z]?)"
    r"(?:\s+(?:Abs\.?|al\.?|cpv\.?)\s*\d+[a-z]?)?"
    r"(?:\s+(?:lit\.?|let\.?|Ziff\.?|ch\.?)\s*[a-z0-9]+)?"
    r"\s+([A-ZÄÖÜ][A-Za-zÄÖÜ]{1,8})\b"
)

LAW_CIT_PARSE_RE = re.compile(r"^Art\.\s*(\d+[a-z]?)(?:\s+Abs\.\s*\d+[a-z]?)?\s+(.+)$")


def setup_drive_and_sync_inputs() -> bool:
    """Create organized Google Drive folders and sync core data if Drive is mounted."""
    if not Path("/content/drive/MyDrive").exists():
        print("[Drive] /content/drive/MyDrive not mounted; using local cache_court_bge_96k/")
        return False

    for d in (DRIVE_DATA, DRIVE_EMB, DRIVE_OUT):
        d.mkdir(parents=True, exist_ok=True)
    print(f"[Drive] Using persistent folder: {DRIVE_ROOT}")

    sync_pairs = [
        (DATA_DIR / "laws_de.csv", DRIVE_DATA / "laws_de.csv"),
        (DATA_DIR / "val.csv", DRIVE_DATA / "val.csv"),
        (DATA_DIR / "test.csv", DRIVE_DATA / "test.csv"),
        (Path("queries_de.csv"), DRIVE_DATA / "queries_de.csv"),
        (Path("court_bge_96k.csv.gz"), DRIVE_DATA / "court_bge_96k.csv.gz"),
        (Path("fusion_v3_candidates.json.gz"), DRIVE_OUT / "fusion_v3_candidates.json.gz"),
    ]
    for src, dst in sync_pairs:
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            print(f"  [Drive] Backed up {src.name} -> {dst}")
        elif not src.exists() and dst.exists():
            src.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst, src)
            print(f"  [Drive] Restored {dst.name} -> {src}")
    return True


def encode_or_load_court_bge(
    encoder: OfflineBGEM3,
    court_texts: list[str],
    cache_dir: Path,
) -> tuple[np.ndarray, sp.csr_matrix]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dense_path = cache_dir / "bge_dense_fp16.npy"
    sparse_path = cache_dir / "bge_sparse.npz"

    if dense_path.exists() and sparse_path.exists():
        print(f"Loading cached court BGE-96k embeddings from {cache_dir} ...")
        dense = np.load(dense_path)
        sparse = sp.load_npz(sparse_path)
        if dense.shape[0] == len(court_texts):
            print(f"  Loaded dense={dense.shape}, sparse nnz={sparse.nnz:,}")
            return dense, sparse
        print("  Cache size mismatch, re-encoding ...")

    print(f"Encoding {len(court_texts):,} BGE court considerations (max_len={COURT_DOC_MAX_LEN}) ...")
    t0 = time.perf_counter()
    dense, sparse = encoder.encode(
        court_texts,
        batch_size=64,
        max_length=COURT_DOC_MAX_LEN,
        show_progress=True,
    )
    np.save(dense_path, dense)
    sp.save_npz(sparse_path, sparse)
    elapsed = time.perf_counter() - t0
    print(
        f"Saved court embeddings to {cache_dir} in {elapsed:.1f}s | "
        f"dense={dense.shape} ({dense_path.stat().st_size/(1024*1024):.1f} MB), sparse nnz={sparse.nnz:,}"
    )
    return dense, sparse


def build_statute_to_court_index(court_texts: list[str]) -> dict[tuple[str, str], list[int]]:
    """Map canonical (art_num, DE_law_code) -> list[court_doc_id] across DE/FR/IT texts."""
    t0 = time.perf_counter()
    inv: dict[tuple[str, str], list[int]] = defaultdict(list)
    for doc_id, txt in enumerate(court_texts):
        seen_keys: set[tuple[str, str]] = set()
        for m in MULTILINGUAL_ART_RE.finditer(txt):
            art_num = m.group(1)
            raw_code = m.group(2).rstrip(".")
            canon = CODE_ALIAS_TO_DE.get(raw_code)
            if canon is not None:
                key = (art_num, canon)
                if key not in seen_keys:
                    seen_keys.add(key)
                    inv[key].append(doc_id)
    print(
        f"  Built multilingual Statute->Court graph: {len(inv):,} unique (art, code) keys "
        f"in {time.perf_counter() - t0:.1f}s"
    )
    return inv


def compute_statute_overlap_scores(
    qids: list[str],
    law_scored_map: dict[str, list[dict[str, Any]]],
    statute_to_court: dict[tuple[str, str], list[int]],
    top_laws_k: int = 15,
    top_court_n: int = STATUTE_TOP_N,
) -> tuple[dict[str, list[int]], dict[str, dict[int, float]]]:
    """Score court docs by weighted overlap with each query's top-K V3 retrieved statutes."""
    top_ids: dict[str, list[int]] = {}
    score_maps: dict[str, dict[int, float]] = {}

    for qid in qids:
        law_items = law_scored_map.get(qid, [])[:top_laws_k]
        court_acc: dict[int, float] = defaultdict(float)
        seen_statutes: set[tuple[str, str]] = set()
        for rank, it in enumerate(law_items, start=1):
            m = LAW_CIT_PARSE_RE.match(it["citation"].strip())
            if not m:
                continue
            key = (m.group(1), m.group(2).strip())
            if key in seen_statutes:
                continue
            seen_statutes.add(key)
            # Weight higher-ranked statutes more strongly, damp very frequent statutes by log df
            docs = statute_to_court.get(key, [])
            if not docs:
                continue
            w = (1.0 / np.sqrt(rank)) * (1.0 / np.log2(2.0 + len(docs)))
            for d in docs:
                court_acc[d] += float(w)

        ranked = sorted(court_acc.keys(), key=lambda d: court_acc[d], reverse=True)[:top_court_n]
        top_ids[qid] = ranked
        score_maps[qid] = dict(court_acc)
    return top_ids, score_maps


def score_bm25_for_split(
    model: FastBM25,
    queries: list[str],
    qids: list[str],
    top_n: int = BM25_TOP_N,
) -> tuple[dict[str, list[int]], dict[str, np.ndarray]]:
    t0 = time.perf_counter()
    top_ids: dict[str, list[int]] = {}
    full_scores: dict[str, np.ndarray] = {}
    for qid, qtext in zip(qids, queries):
        scores = np.zeros(model.n_docs, dtype=np.float32)
        q_counts = Counter(model.tokenizer(qtext))
        for term, qtf in q_counts.items():
            posting = model.postings.get(term)
            if posting is None:
                continue
            d_arr, w_arr = posting
            if qtf == 1:
                scores[d_arr] += w_arr
            else:
                scores[d_arr] += qtf * w_arr
        idx = np.argpartition(scores, -top_n)[-top_n:]
        idx = idx[np.argsort(scores[idx])[::-1]]
        top_ids[qid] = [int(j) for j in idx if scores[j] > 0]
        full_scores[qid] = scores
    print(f"  BM25 scored {len(queries)} queries in {time.perf_counter() - t0:.2f}s")
    return top_ids, full_scores


class CrossEncoderReranker:
    def __init__(self, model_name: str = RERANKER_NAME):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.dtype = torch.float32
        print(f"Loading Reranker {model_name} on {self.device} ({self.dtype}) ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        try:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, dtype=self.dtype
            )
        except TypeError:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, torch_dtype=self.dtype
            )
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def score_pairs(
        self, pairs: list[tuple[str, str]], batch_size: int = RERANK_BATCH_SIZE
    ) -> np.ndarray:
        scores = np.empty(len(pairs), dtype=np.float32)
        t0 = time.perf_counter()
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
        elapsed = time.perf_counter() - t0
        print(f"  Reranked {len(pairs):,} pairs in {elapsed:.1f}s ({len(pairs)/max(elapsed,1e-6):.1f} pairs/s)")
        return scores


def build_court_union(
    qids: list[str],
    bge_mat: np.ndarray,
    bm25_top: dict[str, list[int]],
    bm25_full: dict[str, np.ndarray],
    stat_top: dict[str, list[int]],
    stat_scores: dict[str, dict[int, float]],
    citations: list[str],
    bge_top_n: int = BGE_TOP_N,
) -> dict[str, list[dict[str, Any]]]:
    union_map: dict[str, list[dict[str, Any]]] = {}
    sizes = []
    for i, qid in enumerate(qids):
        bge_row = bge_mat[i]
        bge_idx = np.argpartition(bge_row, -bge_top_n)[-bge_top_n:]
        bge_idx = bge_idx[np.argsort(bge_row[bge_idx])[::-1]]
        bge_rank_map = {int(d): r for r, d in enumerate(bge_idx, start=1)}

        bm25_list = bm25_top[qid]
        bm25_rank_map = {int(d): r for r, d in enumerate(bm25_list, start=1)}
        bm25_row = bm25_full[qid]

        st_list = stat_top[qid]
        st_map = stat_scores[qid]

        pool_ids: list[int] = []
        seen: set[int] = set()
        for d in list(bge_idx) + bm25_list + st_list:
            di = int(d)
            if di not in seen:
                seen.add(di)
                pool_ids.append(di)

        sizes.append(len(pool_ids))
        recs = []
        for d in pool_ids:
            recs.append(
                {
                    "doc_id": d,
                    "citation": citations[d],
                    "in_bge": d in bge_rank_map,
                    "in_bm25": d in bm25_rank_map,
                    "bge_rank": bge_rank_map.get(d, 0),
                    "bge_score": round(float(bge_row[d]), 6),
                    "bm25_rank": bm25_rank_map.get(d, 0),
                    "bm25_score": round(float(bm25_row[d]), 6),
                    "statute_overlap": round(float(st_map.get(d, 0.0)), 6),
                }
            )
        union_map[qid] = recs
    print(
        f"  Built court union pools for {len(qids)} queries | "
        f"avg_size={np.mean(sizes):.1f} (min={min(sizes)}, max={max(sizes)})"
    )
    return union_map


def attach_reranker_scores(
    reranker: CrossEncoderReranker,
    qids: list[str],
    queries_de: list[str],
    union_map: dict[str, list[dict[str, Any]]],
    court_texts: list[str],
) -> None:
    pairs: list[tuple[str, str]] = []
    offsets: list[tuple[str, int, int]] = []
    for qid, q_de in zip(qids, queries_de):
        start = len(pairs)
        for rec in union_map[qid]:
            pairs.append((q_de, court_texts[rec["doc_id"]]))
        offsets.append((qid, start, len(pairs)))

    logits = reranker.score_pairs(pairs)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    for qid, start, end in offsets:
        for rec, lg, pr in zip(union_map[qid], logits[start:end], probs[start:end]):
            rec["rerank_logit"] = round(float(lg), 6)
            rec["rerank_prob"] = round(float(pr), 6)


def main():
    t0 = time.perf_counter()
    drive_ok = setup_drive_and_sync_inputs()
    emb_cache_dir = DRIVE_EMB if drive_ok else Path("cache_court_bge_96k")

    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    qde_df = pd.read_csv(Path("queries_de.csv"))
    qde_map = dict(zip(qde_df["query_id"].astype(str), qde_df["query_de"].astype(str)))

    val_qids = val_df["query_id"].astype(str).tolist()
    test_qids = test_df["query_id"].astype(str).tolist()
    val_en = val_df["query"].astype(str).tolist()
    test_en = test_df["query"].astype(str).tolist()
    val_de = [qde_map[qid] for qid in val_qids]
    test_de = [qde_map[qid] for qid in test_qids]

    print("\nLoading court_bge_96k.csv.gz ...")
    court_df = pd.read_csv(Path("court_bge_96k.csv.gz"))
    citations = court_df["citation"].astype(str).tolist()
    raw_texts = court_df["text"].fillna("").astype(str).tolist()
    court_texts = [f"{c} | {t}" for c, t in zip(citations, raw_texts)]
    print(f"Loaded {len(court_texts):,} BGE court considerations.")

    # Load V3 law candidates for Statute->Court graph signal
    law_data = load_candidates(Path("fusion_v3_candidates.json.gz"))
    law_val_scored = score_candidates_for_split(law_data["val"], strategy="f1_linear")
    law_test_scored = score_candidates_for_split(law_data["test"], strategy="f1_linear")

    # ------------------------------------------------------------------
    # Stage 1A: Multilingual BGE-M3 Hybrid Retrieval over 96K BGE courts
    # ------------------------------------------------------------------
    print("\n[Stage 1A] BGE-M3 EN+DE Bilingual Hybrid over 96K BGE Court Considerations ...")
    encoder = OfflineBGEM3(MODEL_PATH)
    court_dense, court_sparse = encode_or_load_court_bge(encoder, court_texts, emb_cache_dir)

    val_de_d, val_de_s = encoder.encode(val_de, batch_size=8, max_length=QUERY_MAX_LEN)
    val_en_d, val_en_s = encoder.encode(val_en, batch_size=8, max_length=QUERY_MAX_LEN)
    test_de_d, test_de_s = encoder.encode(test_de, batch_size=8, max_length=QUERY_MAX_LEN)
    test_en_d, test_en_s = encoder.encode(test_en, batch_size=8, max_length=QUERY_MAX_LEN)

    val_bge_scores = (
        0.45 * minmax_per_query(val_de_d.astype(np.float32) @ court_dense.T)
        + 0.35 * minmax_per_query((val_de_s @ court_sparse.T).toarray())
        + 0.15 * minmax_per_query(val_en_d.astype(np.float32) @ court_dense.T)
        + 0.05 * minmax_per_query((val_en_s @ court_sparse.T).toarray())
    ).astype(np.float32)

    test_bge_scores = (
        0.45 * minmax_per_query(test_de_d.astype(np.float32) @ court_dense.T)
        + 0.35 * minmax_per_query((test_de_s @ court_sparse.T).toarray())
        + 0.15 * minmax_per_query(test_en_d.astype(np.float32) @ court_dense.T)
        + 0.05 * minmax_per_query((test_en_s @ court_sparse.T).toarray())
    ).astype(np.float32)

    del encoder, court_dense, court_sparse
    del val_de_d, val_de_s, val_en_d, val_en_s, test_de_d, test_de_s, test_en_d, test_en_s
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 1B: BM25-Word+Char4 + Multilingual Statute->Court Graph
    # ------------------------------------------------------------------
    print("\n[Stage 1B] Building BM25-Word+Char4 & Multilingual Statute->Court Graph ...")
    statute_to_court = build_statute_to_court_index(raw_texts)
    val_stat_top, val_stat_scores = compute_statute_overlap_scores(
        val_qids, law_val_scored, statute_to_court
    )
    test_stat_top, test_stat_scores = compute_statute_overlap_scores(
        test_qids, law_test_scored, statute_to_court
    )

    bm25_model = FastBM25(
        tokenizer=tokenize_word_and_char4,
        k1=BM25_K1,
        b=BM25_B,
        min_df=2,
        max_df_ratio=0.5,
    ).fit(court_texts)
    val_bm25_top, val_bm25_full = score_bm25_for_split(bm25_model, val_de, val_qids, top_n=BM25_TOP_N)
    test_bm25_top, test_bm25_full = score_bm25_for_split(bm25_model, test_de, test_qids, top_n=BM25_TOP_N)

    # ------------------------------------------------------------------
    # Stage 1C: Union Candidate Pools
    # ------------------------------------------------------------------
    print("\n[Stage 1C] Building Court Union Pools (BGE Top-150 U BM25 Top-100 U Statute-Link Top-30) ...")
    val_union = build_court_union(
        val_qids, val_bge_scores, val_bm25_top, val_bm25_full,
        val_stat_top, val_stat_scores, citations, bge_top_n=BGE_TOP_N,
    )
    test_union = build_court_union(
        test_qids, test_bge_scores, test_bm25_top, test_bm25_full,
        test_stat_top, test_stat_scores, citations, bge_top_n=BGE_TOP_N,
    )

    del bm25_model, val_bge_scores, test_bge_scores, val_bm25_full, test_bm25_full, statute_to_court
    gc.collect()

    # ------------------------------------------------------------------
    # Stage 2: Unified Cross-Encoder Reranking
    # ------------------------------------------------------------------
    print("\n[Stage 2] Unified Cross-Encoder Reranking (BAAI/bge-reranker-v2-m3) ...")
    reranker = CrossEncoderReranker(RERANKER_NAME)
    attach_reranker_scores(reranker, val_qids, val_de, val_union, court_texts)
    attach_reranker_scores(reranker, test_qids, test_de, test_union, court_texts)

    # ------------------------------------------------------------------
    # Stage 3: Save candidate features locally & to Google Drive
    # ------------------------------------------------------------------
    court_payload = {
        "meta": {
            "corpus": "court_bge_96k",
            "n_docs": len(citations),
            "bge_top_n": BGE_TOP_N,
            "bm25_top_n": BM25_TOP_N,
            "statute_top_n": STATUTE_TOP_N,
            "reranker": RERANKER_NAME,
        },
        "val": val_union,
        "test": test_union,
    }
    with gzip.open(COURT_CANDIDATES_OUT, "wt", encoding="utf-8") as f:
        json.dump(court_payload, f, ensure_ascii=False)
    print(
        f"\n[Stage 3] Saved {COURT_CANDIDATES_OUT} "
        f"({COURT_CANDIDATES_OUT.stat().st_size/(1024*1024):.2f} MB)"
    )
    if drive_ok:
        shutil.copy2(COURT_CANDIDATES_OUT, DRIVE_OUT / COURT_CANDIDATES_OUT.name)
        print(f"  [Drive] Synced -> {DRIVE_OUT / COURT_CANDIDATES_OUT.name}")

    # ------------------------------------------------------------------
    # Stage 4: Joint Laws (V3) + Court (V4) Evaluation & Submission
    # ------------------------------------------------------------------
    print("\n[Stage 4] Running Joint Laws + Court Evaluation & Export ...")
    run_joint_evaluation_and_export(
        law_data=law_data,
        court_data=court_payload,
        data_dir=DATA_DIR,
        out_path=SUBMISSION_OUT,
    )
    if drive_ok:
        shutil.copy2(SUBMISSION_OUT, DRIVE_OUT / SUBMISSION_OUT.name)
        print(f"  [Drive] Synced -> {DRIVE_OUT / SUBMISSION_OUT.name}")

    print(f"\nAll V4 Court + Joint Fusion done in {time.perf_counter() - t0:.1f}s!")


if __name__ == "__main__":
    main()
