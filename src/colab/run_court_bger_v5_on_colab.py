"""V5 Multilingual Language-Matched BGer Court Retrieval (DE / FR / IT) on Colab.

Pipeline:
  1. Stage 0 (Multilingual Query Translation):
     Loads `queries_de.csv` and translates English queries into French (`query_fr`) and
     Italian (`query_it`) via Helsinki-NLP/opus-mt (sentence-chunked, cached to
     `queries_multilingual.csv` & Google Drive).
  2. Stage 1 (Decision-Level Cross-Lingual Statute Index Compression):
     Scans `data/court_considerations.csv` (2.47M rows, cached to Drive) and compresses
     the 2.38M BGer corpus to ~18k-26k BGer considerations/query using V3 Top-K laws.
     Splits each query's BGer pool into language buckets: `de`, `fr`, `it`.
  3. Stage 2 (Language-Matched BM25 Prefilter + Quota Guarantee + Raw Score Sort):
     Runs monolingual `FastBM25` inside each language bucket (`query_de -> de`,
     `query_fr -> fr`, `query_it -> it`). Merges buckets WITHOUT within-bucket rank or
     within-bucket min-max normalization — strictly using per-language minimum quotas
     plus global raw-score sorting.
  4. Stage 3 (Language-Matched BGE-M3 Hybrid + Quota Guarantee + Raw Score Sort):
     Scores every doc strictly against its same-language query (`query_de/fr/it`) using
     bucket-independent raw BGE-M3 dense+sparse score. Selects Top-N for reranking using
     per-language minimum quotas + global raw-score sorting (no within-bucket norm/rank).
  5. Stage 4 (Language-Matched Cross-Encoder Reranking):
     Scores every `(query_<lang>, doc_<lang>)` pair with `BAAI/bge-reranker-v2-m3` so
     the reranker operates strictly monolingually on DE, FR, and IT pairs.
  6. Stage 5 & 6 (Merge with V4 BGE + Joint Laws/Court Evaluation & Export):
     Merges V5 BGer with V4 BGE (`court_bge_v4_candidates.json.gz`), evaluates on val.csv,
     and exports `submission_v5_laws_and_court.csv`.

Usage on Colab:
  # Fast mode (~3-5 min on T4):
  !python run_court_bger_v5_on_colab.py

  # Exhaustive GPU mode (L4/A100; skips BM25 prefilter, encodes full compressed BGer union):
  !python run_court_bger_v5_on_colab.py --encode-full-bger-union
"""

from __future__ import annotations

import argparse
import csv
import gc
import gzip
import json
import math
import os
import pickle
import re
import shutil
import sys
import time
from array import array
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

csv.field_size_limit(sys.maxsize)

if Path("/content/data/laws_de.csv").exists():
    os.chdir("/content")
    if "/content" not in sys.path:
        sys.path.insert(0, "/content")

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from baseline_bge_m3_laws import (
    DATA_DIR,
    MODEL_PATH,
    QUERY_MAX_LEN,
    OfflineBGEM3,
)
from baseline_bm25_laws import (
    BM25_B,
    BM25_K1,
    FastBM25,
    tokenize_word_and_char4,
)
from eval_metrics import parse_citations
from fuse_candidates_local import load_candidates, score_candidates_for_split
from fuse_laws_and_court_local import run_joint_evaluation_and_export

DRIVE_ROOT = Path("/content/drive/MyDrive/Kaggle_Legal_IR_AgentEval")
DRIVE_DATA = DRIVE_ROOT / "data"
DRIVE_INDEX_DIR = DRIVE_ROOT / "indexes"
DRIVE_EMB_V5 = DRIVE_ROOT / "embeddings" / "court_bger_v5_bge_m3"
DRIVE_OUT = DRIVE_ROOT / "outputs"

RERANKER_NAME = "BAAI/bge-reranker-v2-m3"
TRANSLATOR_MODELS = {
    "fr": "Helsinki-NLP/opus-mt-en-fr",
    "it": "Helsinki-NLP/opus-mt-en-it",
    "de": "Helsinki-NLP/opus-mt-en-de",
}
LANGS = ("de", "fr", "it")

COURT_DOC_MAX_LEN = 512
BGE_ENC_BATCH_SIZE = 24
RERANK_BATCH_SIZE = 16
RERANK_MAX_LEN = 1024

QUERIES_MULTI_PATH = Path("queries_multilingual.csv")
BGER_CANDIDATES_OUT = Path("court_bger_v5_candidates.json.gz")
MERGED_COURT_OUT = Path("court_v5_all_candidates.json.gz")
V4_BGE_CANDS_PATH = Path("court_bge_v4_candidates.json.gz")
SUBMISSION_OUT = Path("submission_v5_laws_and_court.csv")
STATUTE_INDEX_NAME = "court_statute_index.pkl"

# Canonical German code -> multilingual (DE/FR/IT) & legacy abbreviations
CANON_TO_ALIASES: dict[str, list[str]] = {
    "StPO": ["StPO", "CPP", "aStPO"],
    "StGB": ["StGB", "CP", "aStGB"],
    "ZGB": ["ZGB", "CC", "aZGB", "aCC"],
    "OR": ["OR", "CO", "aOR", "aCO"],
    "ZPO": ["ZPO", "CPC"],
    "BGG": ["BGG", "LTF", "OJ", "OG"],
    "SchKG": ["SchKG", "LP", "LEF"],
    "ATSG": ["ATSG", "LPGA"],
    "IVG": ["IVG", "LAI"],
    "UVG": ["UVG", "LAA", "LAINF"],
    "BV": ["BV", "Cst", "Cost", "aBV"],
    "StBOG": ["StBOG", "LOAP"],
    "IPRG": ["IPRG", "LDIP"],
    "ELG": ["ELG", "LPC"],
    "AHVG": ["AHVG", "LAVS"],
    "KVG": ["KVG", "LAMal"],
    "AVIG": ["AVIG", "LACI"],
    "USG": ["USG", "LPE"],
    "VwVG": ["VwVG", "PA"],
    "DBG": ["DBG", "LIFD"],
    "StHG": ["StHG", "LHID"],
    "AIG": ["AIG", "LEI", "AuG", "LEtr", "ANAG", "LSEE"],
    "AsylG": ["AsylG", "LAsi"],
    "SVG": ["SVG", "LCR"],
    "BetmG": ["BetmG", "LStup"],
    "UWG": ["UWG", "LCD"],
    "KG": ["KG", "LCart"],
    "URG": ["URG", "LDA"],
    "MSchG": ["MSchG", "LPM"],
    "PatG": ["PatG", "LBI"],
    "DSG": ["DSG", "LPD"],
    "BankG": ["BankG", "LB"],
    "GwG": ["GwG", "LBA"],
    "BEHG": ["BEHG", "LBVM"],
    "FinfraG": ["FinfraG", "LIMF"],
    "FIDLEG": ["FIDLEG", "LSFin"],
    "FINMAG": ["FINMAG", "LFINMA"],
    "VVG": ["VVG", "LCA"],
    "BVG": ["BVG", "LPP"],
    "RPG": ["RPG", "LAT"],
    "GSchG": ["GSchG", "LEaux"],
    "WaG": ["WaG", "LFo"],
    "NHG": ["NHG", "LPN"],
    "MWSTG": ["MWSTG", "LTVA"],
    "VStG": ["VStG", "LIA"],
    "FusG": ["FusG", "LFus"],
    "PartG": ["PartG", "LPart"],
    "BüG": ["BüG", "LN"],
    "LugÜ": ["LugÜ", "CL"],
    "EMRK": ["EMRK", "CEDH"],
    "MVG": ["MVG", "LAM"],
    "EO": ["EO", "LAPG"],
    "EOG": ["EOG", "LAPG"],
    "FamZG": ["FamZG", "LAFam"],
    "ArG": ["ArG", "LTr"],
    "GlG": ["GlG", "LEg"],
    "BEG": ["BEG", "LTI"],
    "BGFA": ["BGFA", "LLCA"],
    "IRSG": ["IRSG", "EIMP"],
    "VStrR": ["VStrR", "DPA"],
    "MStG": ["MStG", "CPM"],
    "JStG": ["JStG", "DPMin"],
    "JStPO": ["JStPO", "PPMin"],
    "OHG": ["OHG", "LAVI"],
    "BGBM": ["BGBM", "LMI"],
    "BöB": ["BöB", "LMP"],
    "EntG": ["EntG", "LEx"],
    "VG": ["VG", "LRCF"],
    "BPG": ["BPG", "LPers"],
    "KKG": ["KKG", "LCC"],
    "PrHG": ["PrHG", "LRFP"],
    "GBV": ["GBV", "ORF"],
}

ALIAS_TO_CANON: dict[str, str] = {}
for _canon, _aliases in CANON_TO_ALIASES.items():
    for _a in _aliases:
        ALIAS_TO_CANON[_a] = _canon

ART_TRIGGER_RE = re.compile(r"\b[Aa]rt\.?\s+(\d+[a-z]?)\b")
TOKEN_RE = re.compile(r"[A-Za-zÄÖÜäöü][A-Za-zÄÖÜäöü0-9]{1,12}")
EXTRA_ART_RE = re.compile(r"(?:,|und|et|e|oder|ou|bis|à|-|–)\s*(\d+[a-z]?)\b")
LAW_CIT_RE = re.compile(r"^Art\.\s*(\d+[a-z]?)\b.*?([A-Za-zÄÖÜäöü0-9\-]+)$")

# Fast, high-precision Swiss legal language detector (DE / FR / IT)
LANG_WORD_RE = re.compile(r"[a-zäöüàâéèêëîïôùûçìò]+")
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
    """Classify Swiss Federal Supreme Court text into 'de', 'fr', or 'it'."""
    sample = text[:1200].lower()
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


def split_sentences(text: str, max_chars: int = 380) -> list[str]:
    """Split long legal queries into sentence chunks safe for OPUS-MT 512-token limit."""
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks: list[str] = []
    cur = ""
    for s in sents:
        if not s:
            continue
        if cur and len(cur) + 1 + len(s) > max_chars:
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        chunks.append(cur)
    return chunks or [text[:max_chars]]


@torch.inference_mode()
def translate_texts_opus(texts: list[str], target_lang: str, batch_size: int = 16) -> list[str]:
    model_name = TRANSLATOR_MODELS[target_lang]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Translating {len(texts)} queries EN -> {target_lang.upper()} using {model_name} on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    model.eval()

    all_chunks: list[str] = []
    offsets: list[tuple[int, int]] = []
    for t in texts:
        ch = split_sentences(t)
        offsets.append((len(all_chunks), len(all_chunks) + len(ch)))
        all_chunks.extend(ch)

    translated_chunks: list[str] = []
    for start in range(0, len(all_chunks), batch_size):
        batch = all_chunks[start : start + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=480,
            return_tensors="pt",
        ).to(device)
        out = model.generate(**enc, max_new_tokens=480, num_beams=2)
        dec = tokenizer.batch_decode(out, skip_special_tokens=True)
        translated_chunks.extend(dec)

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return [" ".join(translated_chunks[s:e]).strip() for s, e in offsets]


def load_or_build_multilingual_queries(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    drive_ok: bool,
) -> dict[str, dict[str, str]]:
    """Return {lang: {qid: query_text}} for lang in ('en', 'de', 'fr', 'it')."""
    all_df = pd.concat(
        [val_df[["query_id", "query"]], test_df[["query_id", "query"]]],
        ignore_index=True,
    )
    all_qids = all_df["query_id"].astype(str).tolist()
    en_map = dict(zip(all_qids, all_df["query"].astype(str).tolist()))

    # Start from existing queries_multilingual.csv if present
    existing: dict[str, dict[str, str]] = {"en": en_map, "de": {}, "fr": {}, "it": {}}
    if QUERIES_MULTI_PATH.exists():
        mdf = pd.read_csv(QUERIES_MULTI_PATH)
        for lang in LANGS:
            col = f"query_{lang}"
            if col in mdf.columns:
                existing[lang] = dict(
                    zip(mdf["query_id"].astype(str), mdf[col].fillna("").astype(str))
                )

    # Load existing German translations from queries_de.csv if available
    if Path("queries_de.csv").exists():
        qde_df = pd.read_csv(Path("queries_de.csv"))
        for qid, q_de in zip(
            qde_df["query_id"].astype(str), qde_df["query_de"].fillna("").astype(str)
        ):
            if q_de.strip() and not existing["de"].get(qid, "").strip():
                existing["de"][qid] = q_de

    changed = False
    for lang in LANGS:
        missing_qids = [qid for qid in all_qids if not existing[lang].get(qid, "").strip()]
        if missing_qids:
            en_inputs = [en_map[qid] for qid in missing_qids]
            tr_outputs = translate_texts_opus(en_inputs, target_lang=lang)
            for qid, tr in zip(missing_qids, tr_outputs):
                existing[lang][qid] = tr
            changed = True

    if changed or not QUERIES_MULTI_PATH.exists():
        out_df = pd.DataFrame(
            {
                "query_id": all_qids,
                "query_en": [existing["en"][q] for q in all_qids],
                "query_de": [existing["de"][q] for q in all_qids],
                "query_fr": [existing["fr"][q] for q in all_qids],
                "query_it": [existing["it"][q] for q in all_qids],
            }
        )
        out_df.to_csv(QUERIES_MULTI_PATH, index=False)
        print(f"Saved multilingual queries -> {QUERIES_MULTI_PATH}")
        if drive_ok:
            shutil.copy2(QUERIES_MULTI_PATH, DRIVE_DATA / QUERIES_MULTI_PATH.name)
            print(f"  [Drive] Synced -> {DRIVE_DATA / QUERIES_MULTI_PATH.name}")
    else:
        print(f"Loaded cached DE/FR/IT queries from {QUERIES_MULTI_PATH}")

    return existing


class CrossEncoderReranker:
    """FP16 Cross-Encoder wrapper for BAAI/bge-reranker-v2-m3."""

    def __init__(self, model_name: str = RERANKER_NAME, max_length: int = RERANK_MAX_LEN):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.max_length = max_length
        print(f"Loading reranker {model_name} on {self.device} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def score_pairs(
        self, pairs: list[tuple[str, str]], batch_size: int = RERANK_BATCH_SIZE
    ) -> np.ndarray:
        if not pairs:
            return np.zeros((0,), dtype=np.float32)
        scores = np.empty(len(pairs), dtype=np.float32)
        t0 = time.perf_counter()
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            qs = [q for q, _ in batch]
            ds = [d for _, d in batch]
            enc = self.tokenizer(
                qs,
                ds,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc).logits.squeeze(-1).float().cpu().numpy()
            scores[start : start + len(batch)] = logits
            if (start // batch_size) % 40 == 0 and start > 0:
                print(
                    f"  Reranked {start}/{len(pairs)} pairs in {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
        print(f"  Reranked {len(pairs)} pairs in {time.perf_counter() - t0:.1f}s")
        return scores


def setup_drive_and_sync_inputs() -> bool:
    if not Path("/content/drive/MyDrive").exists():
        print("[Drive] /content/drive/MyDrive not mounted; running with local paths.")
        return False

    for d in (DRIVE_DATA, DRIVE_INDEX_DIR, DRIVE_EMB_V5, DRIVE_OUT):
        d.mkdir(parents=True, exist_ok=True)
    print(f"[Drive] Using persistent folder: {DRIVE_ROOT}")

    sync_pairs = [
        (DATA_DIR / "laws_de.csv", DRIVE_DATA / "laws_de.csv"),
        (DATA_DIR / "val.csv", DRIVE_DATA / "val.csv"),
        (DATA_DIR / "test.csv", DRIVE_DATA / "test.csv"),
        (Path("queries_de.csv"), DRIVE_DATA / "queries_de.csv"),
        (QUERIES_MULTI_PATH, DRIVE_DATA / QUERIES_MULTI_PATH.name),
        (Path("fusion_v3_candidates.json.gz"), DRIVE_OUT / "fusion_v3_candidates.json.gz"),
        (V4_BGE_CANDS_PATH, DRIVE_OUT / V4_BGE_CANDS_PATH.name),
        (Path(STATUTE_INDEX_NAME), DRIVE_INDEX_DIR / STATUTE_INDEX_NAME),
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


def load_law_codes(laws_path: Path) -> tuple[set[str], set[str]]:
    law_cits: set[str] = set()
    codes: set[str] = set(ALIAS_TO_CANON.keys())
    with laws_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cit = r["citation"].strip()
            law_cits.add(cit)
            m = LAW_CIT_RE.match(cit)
            if m:
                code = m.group(2)
                if len(code) >= 2 and any(ch.isalpha() for ch in code):
                    codes.add(code)
                    if code not in ALIAS_TO_CANON:
                        ALIAS_TO_CANON[code] = code
    return law_cits, codes


def parse_law_citation(cit: str) -> tuple[str, str] | None:
    m = LAW_CIT_RE.match(cit.strip())
    if not m:
        return None
    art, code = m.group(1), m.group(2)
    return art, ALIAS_TO_CANON.get(code, code)


def get_decision_id(cit: str) -> str:
    idx = cit.find(" E. ")
    return cit[:idx].strip() if idx != -1 else cit.strip()


def is_bge(cit: str) -> bool:
    return cit.startswith("BGE ")


def extract_statute_pairs(text: str, known_codes: set[str]) -> set[str]:
    if "rt." not in text and "rt " not in text:
        return set()
    pairs: set[str] = set()
    for m in ART_TRIGGER_RE.finditer(text):
        art1 = m.group(1)
        win_start = m.end()
        window = text[win_start : win_start + 55]
        for stop_ch in (";", "\n", ")"):
            p = window.find(stop_ch)
            if p != -1:
                window = window[:p]
        found_code = None
        code_pos = len(window)
        for tm in TOKEN_RE.finditer(window):
            tok = tm.group(0)
            if tok in known_codes:
                found_code = ALIAS_TO_CANON[tok]
                code_pos = tm.start()
                break
        if found_code is None:
            continue
        pairs.add(f"{art1}|{found_code}")
        prefix = window[:code_pos]
        if prefix and any(ch.isdigit() for ch in prefix):
            cleaned = re.sub(
                r"\b(?:Abs|al|cpv|Ziff|ch|Satz|phr)\.?\s*\d+[a-z]?", "", prefix
            )
            for em in EXTRA_ART_RE.finditer(cleaned):
                pairs.add(f"{em.group(1)}|{found_code}")
    return pairs


def load_or_build_statute_index(
    court_csv: Path,
    known_codes: set[str],
    index_path: Path,
    drive_ok: bool,
    rebuild: bool = False,
) -> dict[str, Any]:
    if index_path.exists() and not rebuild:
        t0 = time.perf_counter()
        print(f"Loading cached statute index from {index_path} ...")
        with index_path.open("rb") as f:
            idx = pickle.load(f)
        print(
            f"  Loaded {idx['total_rows']:,} rows, {len(idx['dec_ids']):,} decisions, "
            f"{len(idx['statute_to_decs']):,} statute keys in {time.perf_counter() - t0:.1f}s"
        )
        return idx

    print(f"Building Decision-level Cross-Lingual Statute Index from {court_csv} ...")
    t0 = time.perf_counter()
    dec_id_to_idx: dict[str, int] = {}
    dec_ids: list[str] = []
    dec_citations: list[list[str]] = []
    dec_is_bge = bytearray()
    statute_to_dec_sets: dict[str, set[int]] = defaultdict(set)
    total_rows = 0

    with court_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            total_rows += 1
            cit = r["citation"].strip()
            dec_id = get_decision_id(cit)
            dec_idx = dec_id_to_idx.get(dec_id)
            if dec_idx is None:
                dec_idx = len(dec_ids)
                dec_id_to_idx[dec_id] = dec_idx
                dec_ids.append(dec_id)
                dec_citations.append([cit])
                dec_is_bge.append(1 if is_bge(cit) else 0)
            else:
                dec_citations[dec_idx].append(cit)

            pairs = extract_statute_pairs(r["text"], known_codes)
            for p in pairs:
                statute_to_dec_sets[p].add(dec_idx)

            if total_rows % 500_000 == 0:
                print(
                    f"  Scanned {total_rows:,} rows ({len(dec_ids):,} decs) in {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

    statute_to_decs = {k: array("I", sorted(s)) for k, s in statute_to_dec_sets.items()}
    idx = {
        "total_rows": total_rows,
        "dec_ids": dec_ids,
        "dec_citations": dec_citations,
        "dec_is_bge": bytes(dec_is_bge),
        "statute_to_decs": statute_to_decs,
    }
    with index_path.open("wb") as f:
        pickle.dump(idx, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(
        f"Built & saved {index_path} ({index_path.stat().st_size/(1024*1024):.1f} MB) "
        f"in {time.perf_counter() - t0:.1f}s"
    )
    if drive_ok:
        shutil.copy2(index_path, DRIVE_INDEX_DIR / index_path.name)
        print(f"  [Drive] Synced -> {DRIVE_INDEX_DIR / index_path.name}")
    return idx


def collect_bger_pools(
    index_obj: dict[str, Any],
    qids: list[str],
    law_scored_map: dict[str, list[dict[str, Any]]],
    top_k_laws: int = 25,
    max_df: int = 5000,
) -> tuple[dict[str, dict[str, float]], set[str]]:
    s2d: dict[str, array] = index_obj["statute_to_decs"]
    dec_cits: list[list[str]] = index_obj["dec_citations"]
    dec_bge: bytes = index_obj["dec_is_bge"]
    n_decs = len(dec_cits)

    per_q_pools: dict[str, dict[str, float]] = {}
    union_cits: set[str] = set()

    for qid in qids:
        top_laws = sorted(
            law_scored_map[qid],
            key=lambda x: x["rerank_logit"],
            reverse=True,
        )[:top_k_laws]

        stat_weights: dict[str, float] = {}
        for it in top_laws:
            parsed = parse_law_citation(it["citation"])
            if parsed is None:
                continue
            key = f"{parsed[0]}|{parsed[1]}"
            w = 0.25 + float(it["rerank_prob"])
            if key not in stat_weights or w > stat_weights[key]:
                stat_weights[key] = w

        dec_scores: dict[int, float] = defaultdict(float)
        for key, w in stat_weights.items():
            decs = s2d.get(key)
            if not decs or len(decs) > max_df:
                continue
            idf = math.log(1.0 + (n_decs + 1.0) / (len(decs) + 50.0))
            contrib = (w ** 2) * (0.35 + 0.65 * (idf / 8.0))
            for d in decs:
                if not dec_bge[d]:
                    dec_scores[d] += contrib

        cit_scores: dict[str, float] = {}
        for d, sc in dec_scores.items():
            for c in dec_cits[d]:
                cit_scores[c] = sc
                union_cits.add(c)
        per_q_pools[qid] = cit_scores

    sizes = [len(v) for v in per_q_pools.values()]
    print(
        f"  Collected BGer pools for {len(qids)} queries (Top-{top_k_laws} laws, df<={max_df}): "
        f"mean={np.mean(sizes):,.0f}, med={np.median(sizes):,.0f}, max={max(sizes):,} | "
        f"unique union={len(union_cits):,}"
    )
    return per_q_pools, union_cits


def load_texts_and_langs(
    court_csv: Path, needed_citations: set[str]
) -> tuple[dict[str, str], dict[str, str]]:
    """Single streaming pass over court_considerations.csv (or .csv.gz) returning texts and DE/FR/IT langs."""
    t0 = time.perf_counter()
    texts: dict[str, str] = {}
    langs: dict[str, str] = {}
    lang_cnt = Counter()
    opener = gzip.open if court_csv.suffix == ".gz" else open
    with opener(court_csv, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            c = r["citation"].strip()
            if c in needed_citations:
                txt = r["text"]
                texts[c] = txt
                lg = detect_lang(txt)
                langs[c] = lg
                lang_cnt[lg] += 1
    print(
        f"  Loaded {len(texts):,}/{len(needed_citations):,} BGer texts in {time.perf_counter() - t0:.1f}s | "
        f"lang split: {dict(lang_cnt)}"
    )
    return texts, langs


def quota_plus_raw_select(
    scored_items: list[tuple[str, str, float]],
    quotas: dict[str, int],
    total_cap: int,
) -> list[str]:
    """Merge language buckets via Quota Guarantee + Global Raw Score Sort.

    Strictly avoids within-bucket rank merging or within-bucket min-max normalization:
      1. For each language bucket, guarantee up to `quotas[lang]` top items by raw score.
      2. Fill remaining slots up to `total_cap` from all unselected items across all buckets
         sorted purely by descending raw score.
    """
    by_lang: dict[str, list[tuple[str, float]]] = {lg: [] for lg in LANGS}
    for cid, lg, sc in scored_items:
        by_lang[lg].append((cid, sc))

    selected: list[str] = []
    selected_set: set[str] = set()
    leftovers: list[tuple[str, float]] = []

    for lg in LANGS:
        bucket = sorted(by_lang[lg], key=lambda x: x[1], reverse=True)
        q = quotas.get(lg, 0)
        for cid, _sc in bucket[:q]:
            if cid not in selected_set:
                selected.append(cid)
                selected_set.add(cid)
        leftovers.extend(bucket[q:])

    if len(selected) < total_cap and leftovers:
        leftovers.sort(key=lambda x: x[1], reverse=True)
        for cid, _sc in leftovers:
            if cid not in selected_set:
                selected.append(cid)
                selected_set.add(cid)
                if len(selected) >= total_cap:
                    break

    return selected


def _score_fast_bm25_query(bm25: FastBM25, qtext: str) -> np.ndarray:
    scores = np.zeros(bm25.n_docs, dtype=np.float32)
    q_counts = Counter(bm25.tokenizer(qtext))
    for term, qtf in q_counts.items():
        posting = bm25.postings.get(term)
        if posting is None:
            continue
        d_arr, w_arr = posting
        if qtf == 1:
            scores[d_arr] += w_arr
        else:
            scores[d_arr] += qtf * w_arr
    return scores


def bm25_prefilter_multilingual(
    all_qids: list[str],
    q_multi: dict[str, dict[str, str]],
    per_q_pools: dict[str, dict[str, float]],
    cit_to_text: dict[str, str],
    cit_to_lang: dict[str, str],
    bm25_total_cap: int = 600,
    bm25_quotas: dict[str, int] | None = None,
    stat_total_cap: int = 150,
    stat_quotas: dict[str, int] | None = None,
) -> tuple[dict[str, dict[str, tuple[float, int, float, str]]], set[str]]:
    """Stage 2: Fit 3 monolingual BM25 indices (DE / FR / IT) once, score per-query pools,
    and merge via Quota Guarantee + Global Raw Score Sort (no within-bucket norm/rank)."""
    if bm25_quotas is None:
        bm25_quotas = {"de": 160, "fr": 160, "it": 60}
    if stat_quotas is None:
        stat_quotas = {"de": 45, "fr": 45, "it": 20}

    t0 = time.perf_counter()
    # Partition all needed citations across all_qids into 3 language corpora
    needed_by_lang: dict[str, set[str]] = {lg: set() for lg in LANGS}
    for qid in all_qids:
        for c in per_q_pools[qid].keys():
            if c in cit_to_text:
                needed_by_lang[cit_to_lang[c]].add(c)

    bm25_by_lang: dict[str, FastBM25] = {}
    cit_to_lidx: dict[str, dict[str, int]] = {}
    for lg in LANGS:
        cits_lg = sorted(needed_by_lang[lg])
        if not cits_lg:
            continue
        print(f"  Fitting monolingual BM25 [{lg.upper()}] over {len(cits_lg):,} BGer docs ...")
        docs_lg = [f"{c} | {cit_to_text[c]}" for c in cits_lg]
        bm25_by_lang[lg] = FastBM25(
            tokenizer=tokenize_word_and_char4,
            k1=BM25_K1,
            b=BM25_B,
            min_df=2,
            max_df_ratio=0.6,
        ).fit(docs_lg)
        cit_to_lidx[lg] = {c: i for i, c in enumerate(cits_lg)}

    prefiltered: dict[str, dict[str, tuple[float, int, float, str]]] = {}
    surviving_union: set[str] = set()

    for qid in all_qids:
        pool_map = per_q_pools[qid]
        bm25_raw_map: dict[str, float] = {}
        bm25_scored_items: list[tuple[str, str, float]] = []
        stat_scored_items: list[tuple[str, str, float]] = []

        for lg in LANGS:
            if lg not in bm25_by_lang:
                continue
            lidx_map = cit_to_lidx[lg]
            q_cits = [c for c in pool_map.keys() if c in lidx_map]
            if not q_cits:
                continue
            full_scores = _score_fast_bm25_query(bm25_by_lang[lg], q_multi[lg][qid])
            for c in q_cits:
                fsc = float(full_scores[lidx_map[c]])
                bm25_raw_map[c] = fsc
                bm25_scored_items.append((c, lg, fsc))
                stat_scored_items.append((c, lg, float(pool_map[c]) + 1e-6 * fsc))

        global_bm25_order = sorted(bm25_raw_map.items(), key=lambda x: x[1], reverse=True)
        global_bm25_rank = {c: r + 1 for r, (c, _) in enumerate(global_bm25_order)}

        chosen_bm25 = quota_plus_raw_select(bm25_scored_items, bm25_quotas, bm25_total_cap)
        chosen_stat = quota_plus_raw_select(stat_scored_items, stat_quotas, stat_total_cap)

        chosen_all = list(dict.fromkeys(chosen_bm25 + chosen_stat))
        q_out: dict[str, tuple[float, int, float, str]] = {}
        for c in chosen_all:
            lg = cit_to_lang[c]
            q_out[c] = (bm25_raw_map[c], global_bm25_rank[c], float(pool_map[c]), lg)
            surviving_union.add(c)
        prefiltered[qid] = q_out

    print(
        f"  Stage 2 multilingual BM25 prefilter done for {len(all_qids)} queries in "
        f"{time.perf_counter() - t0:.1f}s (surviving union={len(surviving_union):,})"
    )
    return prefiltered, surviving_union


def score_bge_m3_multilingual(
    encoder: OfflineBGEM3,
    split_qids: list[str],
    q_multi: dict[str, dict[str, str]],
    split_prefiltered: dict[str, dict[str, tuple[float, int, float, str]]],
    cit_to_uid: dict[str, int],
    doc_dense: np.ndarray,
    doc_sparse: sp.csr_matrix,
    rerank_top_n: int = 150,
    rerank_quotas: dict[str, int] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Stage 3: Strictly language-matched BGE-M3 raw scoring + Quota Guarantee + Raw Score Sort.

    Each doc of language L is scored ONLY against query_<L> using bucket-independent raw scores:
      bge_raw = 0.70 * dense_cosine_raw + 0.30 * tanh(sparse_dot_raw / 2.0)
    No within-bucket normalization or within-bucket rank is used anywhere.
    """
    if rerank_quotas is None:
        rerank_quotas = {"de": 45, "fr": 45, "it": 15}

    # Encode queries in all 3 languages
    q_enc: dict[str, tuple[np.ndarray, sp.csr_matrix]] = {}
    for lg in LANGS:
        q_texts = [q_multi[lg][qid] for qid in split_qids]
        q_enc[lg] = encoder.encode(q_texts, batch_size=8, max_length=QUERY_MAX_LEN)

    union_map: dict[str, list[dict[str, Any]]] = {}
    for qi, qid in enumerate(split_qids):
        q_dict = split_prefiltered[qid]
        if not q_dict:
            union_map[qid] = []
            continue

        # Partition query's surviving docs by language
        cits_by_lang: dict[str, list[str]] = {lg: [] for lg in LANGS}
        for c, (_bm, _rk, _st, lg) in q_dict.items():
            cits_by_lang[lg].append(c)

        bge_raw_items: list[tuple[str, str, float]] = []
        detail_map: dict[str, tuple[float, float, float]] = {}

        for lg in LANGS:
            cits = cits_by_lang[lg]
            if not cits:
                continue
            uids = np.array([cit_to_uid[c] for c in cits], dtype=np.int64)
            q_d, q_s = q_enc[lg]

            dense_raw = (q_d[qi : qi + 1].astype(np.float32) @ doc_dense[uids].T).ravel()
            sparse_raw = (q_s[qi : qi + 1] @ doc_sparse[uids].T).toarray().ravel()
            # Bucket-independent monotonic raw hybrid score (no per-bucket min-max!)
            bge_raw = (0.70 * dense_raw + 0.30 * np.tanh(sparse_raw / 2.0)).astype(np.float32)

            for c, d_r, s_r, b_r in zip(cits, dense_raw, sparse_raw, bge_raw):
                fb = float(b_r)
                detail_map[c] = (fb, float(d_r), float(s_r))
                bge_raw_items.append((c, lg, fb))

        # Global raw BGE rank across all languages
        global_bge_order = sorted(bge_raw_items, key=lambda x: x[2], reverse=True)
        global_bge_rank = {c: r + 1 for r, (c, _, _) in enumerate(global_bge_order)}

        # Select Top-rerank_top_n via Quota Guarantee + Global Raw BGE Score Sort
        selected_cits = quota_plus_raw_select(bge_raw_items, rerank_quotas, rerank_top_n)

        recs: list[dict[str, Any]] = []
        for c in selected_cits:
            bm_val, bm_rk, st_val, lg = q_dict[c]
            b_r, d_r, s_r = detail_map[c]
            recs.append(
                {
                    "doc_id": int(cit_to_uid[c]),
                    "citation": c,
                    "lang": lg,
                    "is_bge": False,
                    "bge_rank": int(global_bge_rank[c]),
                    "bge_score": round(b_r, 6),
                    "bge_dense_raw": round(d_r, 6),
                    "bge_sparse_raw": round(s_r, 6),
                    "bm25_rank": int(bm_rk),
                    "bm25_score": round(float(bm_val), 6),
                    "statute_overlap": round(float(st_val), 6),
                }
            )
        union_map[qid] = recs

    return union_map


def print_val_bger_recall(
    stage_name: str,
    val_df: pd.DataFrame,
    law_cits: set[str],
    cand_map: dict[str, Any],
    cit_to_lang: dict[str, str],
) -> None:
    hit = tot = 0
    by_lang_hit = Counter()
    by_lang_tot = Counter()
    for row in val_df.itertuples(index=False):
        qid = str(row.query_id)
        gold = parse_citations(str(row.gold_citations))
        gold_bger = [c for c in gold if c not in law_cits and not is_bge(c)]
        entry = cand_map[qid]
        cset = set(entry.keys()) if isinstance(entry, dict) else set(it["citation"] for it in entry)
        for g in gold_bger:
            lg = cit_to_lang.get(g, "?")
            tot += 1
            by_lang_tot[lg] += 1
            if g in cset:
                hit += 1
                by_lang_hit[lg] += 1
    lang_str = ", ".join(
        f"{lg}:{by_lang_hit[lg]}/{by_lang_tot[lg]}"
        for lg in ("de", "fr", "it")
        if by_lang_tot[lg] > 0
    )
    print(
        f"  [VAL BGer Recall | {stage_name:28s}] {hit:2d}/{tot} ({hit/max(tot,1):5.1%}) | {lang_str}"
    )


def merge_v4_bge_and_v5_bger(
    v4_payload: dict[str, Any],
    v5_bger_payload: dict[str, Any],
) -> dict[str, Any]:
    merged: dict[str, Any] = {
        "meta": {
            "corpus": "court_bge_96k + court_bger_multilingual_v5",
            "v4_meta": v4_payload.get("meta", {}),
            "v5_meta": v5_bger_payload.get("meta", {}),
        },
        "val": {},
        "test": {},
    }
    for split in ("val", "test"):
        for qid in v4_payload[split].keys():
            seen: set[str] = set()
            combined: list[dict[str, Any]] = []
            for it in v4_payload[split][qid]:
                c = it["citation"]
                if c not in seen:
                    seen.add(c)
                    rec = dict(it)
                    rec["is_bge"] = True
                    combined.append(rec)
            for it in v5_bger_payload[split].get(qid, []):
                c = it["citation"]
                if c not in seen:
                    seen.add(c)
                    rec = dict(it)
                    rec["is_bge"] = False
                    combined.append(rec)
            merged[split][qid] = combined
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(
        description="V5 Multilingual (DE/FR/IT) Language-Matched BGer Retrieval on Colab"
    )
    parser.add_argument("--top-k-laws", type=int, default=25)
    parser.add_argument("--max-df", type=int, default=5000)
    # Stage 2 BM25 prefilter caps & per-language minimum quotas
    parser.add_argument("--bm25-total-cap", type=int, default=600)
    parser.add_argument("--bm25-quota-de", type=int, default=160)
    parser.add_argument("--bm25-quota-fr", type=int, default=160)
    parser.add_argument("--bm25-quota-it", type=int, default=60)
    parser.add_argument("--stat-total-cap", type=int, default=150)
    parser.add_argument("--stat-quota-de", type=int, default=45)
    parser.add_argument("--stat-quota-fr", type=int, default=45)
    parser.add_argument("--stat-quota-it", type=int, default=20)
    # Stage 3 -> Stage 4 reranker input cap & per-language minimum quotas
    parser.add_argument("--rerank-top-n", type=int, default=150)
    parser.add_argument("--rerank-quota-de", type=int, default=45)
    parser.add_argument("--rerank-quota-fr", type=int, default=45)
    parser.add_argument("--rerank-quota-it", type=int, default=15)
    parser.add_argument(
        "--encode-full-bger-union",
        action="store_true",
        help="Skip Stage 2 BM25 prefilter and encode the full compressed BGer union with BGE-M3 (best on L4/A100).",
    )
    parser.add_argument("--precomputed-pools", type=Path, default=Path("v5_bger_pools.json.gz"))
    parser.add_argument("--bger-texts-gz", type=Path, default=Path("court_bger_union_v5.csv.gz"))
    parser.add_argument("--rebuild-index", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    drive_ok = setup_drive_and_sync_inputs()

    use_precomputed = args.precomputed_pools.exists() and args.bger_texts_gz.exists()
    court_csv = args.bger_texts_gz if use_precomputed else (DATA_DIR / "court_considerations.csv")
    if not court_csv.exists():
        alt = DRIVE_DATA / "court_considerations.csv"
        if alt.exists():
            court_csv = alt
        else:
            raise FileNotFoundError(
                f"Cannot find {court_csv} or {alt}. Provide court_bger_union_v5.csv.gz or data/court_considerations.csv."
            )

    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    val_qids = val_df["query_id"].astype(str).tolist()
    test_qids = test_df["query_id"].astype(str).tolist()

    # ------------------------------------------------------------------
    # Stage 0: Multilingual Query Translation (DE / FR / IT)
    # ------------------------------------------------------------------
    print("\n[Stage 0] Loading / Translating DE, FR, IT Queries ...")
    q_multi = load_or_build_multilingual_queries(val_df, test_df, drive_ok=drive_ok)

    law_cits, known_codes = load_law_codes(DATA_DIR / "laws_de.csv")
    law_data = load_candidates(Path("fusion_v3_candidates.json.gz"))
    law_val_scored = score_candidates_for_split(law_data["val"], strategy="f1_linear")
    law_test_scored = score_candidates_for_split(law_data["test"], strategy="f1_linear")

    # ------------------------------------------------------------------
    # Stage 1: Decision-Level Cross-Lingual Statute Index Compression
    # ------------------------------------------------------------------
    if use_precomputed:
        print(f"\n[Stage 1] Loading precomputed BGer pools from {args.precomputed_pools} ...")
        with gzip.open(args.precomputed_pools, "rt", encoding="utf-8") as f:
            pre_obj = json.load(f)
        val_pools = pre_obj["val"]
        test_pools = pre_obj["test"]
        val_union_cits = {c for m in val_pools.values() for c in m.keys()}
        test_union_cits = {c for m in test_pools.values() for c in m.keys()}
        print(f"  Loaded val_union={len(val_union_cits):,}, test_union={len(test_union_cits):,}")
    else:
        print("\n[Stage 1] Decision-Level Cross-Lingual Statute Index -> Compressed BGer Pools ...")
        index_obj = load_or_build_statute_index(
            court_csv=court_csv,
            known_codes=known_codes,
            index_path=Path(STATUTE_INDEX_NAME),
            drive_ok=drive_ok,
            rebuild=args.rebuild_index,
        )
        val_pools, val_union_cits = collect_bger_pools(
            index_obj, val_qids, law_val_scored, top_k_laws=args.top_k_laws, max_df=args.max_df
        )
        test_pools, test_union_cits = collect_bger_pools(
            index_obj, test_qids, law_test_scored, top_k_laws=args.top_k_laws, max_df=args.max_df
        )
        del index_obj
        gc.collect()

    all_needed_cits = val_union_cits | test_union_cits

    print(f"\nStreaming texts & detecting DE/FR/IT for {len(all_needed_cits):,} unique BGer considerations ...")
    cit_to_text, cit_to_lang = load_texts_and_langs(court_csv, all_needed_cits)
    print_val_bger_recall("Stage 1: Statute-Compressed", val_df, law_cits, val_pools, cit_to_lang)

    # ------------------------------------------------------------------
    # Stage 2: Language-Matched BM25 Prefilter + Quota Guarantee + Raw Score Sort
    # ------------------------------------------------------------------
    bm25_quotas = {"de": args.bm25_quota_de, "fr": args.bm25_quota_fr, "it": args.bm25_quota_it}
    stat_quotas = {"de": args.stat_quota_de, "fr": args.stat_quota_fr, "it": args.stat_quota_it}

    if args.encode_full_bger_union:
        print("\n[Stage 2] --encode-full-bger-union enabled: skipping BM25 prefilter ...")
        val_pref = {
            qid: {
                c: (0.0, 0, sc, cit_to_lang[c])
                for c, sc in val_pools[qid].items()
                if c in cit_to_text
            }
            for qid in val_qids
        }
        test_pref = {
            qid: {
                c: (0.0, 0, sc, cit_to_lang[c])
                for c, sc in test_pools[qid].items()
                if c in cit_to_text
            }
            for qid in test_qids
        }
        surviving_cits = sorted(cit_to_text.keys())
    else:
        stage2_cache = Path("v5_stage2_pref.pkl.gz")
        if stage2_cache.exists():
            print(f"\n[Stage 2] Loading cached BM25 prefilter from {stage2_cache} ...")
            with gzip.open(stage2_cache, "rb") as f:
                val_pref, test_pref, surviving_cits = pickle.load(f)
        else:
            print(
                f"\n[Stage 2] Language-Matched BM25 (DE/FR/IT buckets) + Quota Guarantee + Raw Score Sort "
                f"(bm25_cap={args.bm25_total_cap}, quotas={bm25_quotas}; stat_cap={args.stat_total_cap}) ..."
            )
            all_pools = {**val_pools, **test_pools}
            all_pref, all_surv = bm25_prefilter_multilingual(
                val_qids + test_qids, q_multi, all_pools, cit_to_text, cit_to_lang,
                bm25_total_cap=args.bm25_total_cap, bm25_quotas=bm25_quotas,
                stat_total_cap=args.stat_total_cap, stat_quotas=stat_quotas,
            )
            val_pref = {qid: all_pref[qid] for qid in val_qids}
            test_pref = {qid: all_pref[qid] for qid in test_qids}
            surviving_cits = sorted(all_surv)
            with gzip.open(stage2_cache, "wb") as f:
                pickle.dump((val_pref, test_pref, surviving_cits), f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"  Cached Stage 2 prefilter -> {stage2_cache} ({len(surviving_cits):,} docs)")
        print_val_bger_recall(
            "Stage 2: Lang-BM25+Quota", val_df, law_cits, val_pref, cit_to_lang
        )

    # ------------------------------------------------------------------
    # Stage 3: Language-Matched BGE-M3 Raw Scoring + Quota Guarantee + Raw Score Sort
    # ------------------------------------------------------------------
    rerank_quotas = {
        "de": args.rerank_quota_de,
        "fr": args.rerank_quota_fr,
        "it": args.rerank_quota_it,
    }
    print(
        f"\n[Stage 3] Language-Matched BGE-M3 over {len(surviving_cits):,} BGer candidates "
        f"(rerank_top_n={args.rerank_top_n}, quotas={rerank_quotas}, raw-score merge) ..."
    )
    cit_to_uid = {c: i for i, c in enumerate(surviving_cits)}
    surviving_docs = [f"{c} | {cit_to_text[c]}" for c in surviving_cits]

    encoder = OfflineBGEM3(MODEL_PATH)
    # T4 (sm_75) lacks native bf16 Tensor Cores; cast to fp16 for 4x speed & lower VRAM
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8:
        encoder.model = encoder.model.half()
        encoder.sparse_linear = encoder.sparse_linear.half()
        encoder.dtype = torch.float16
        print("  [GPU] Cast BGE-M3 (+ sparse_linear) to float16 for T4 Tensor Cores (batch_size=24)")
    doc_dense, doc_sparse = encoder.encode(
        surviving_docs,
        batch_size=BGE_ENC_BATCH_SIZE,
        max_length=COURT_DOC_MAX_LEN,
        show_progress=True,
    )

    val_bger_union = score_bge_m3_multilingual(
        encoder, val_qids, q_multi, val_pref, cit_to_uid, doc_dense, doc_sparse,
        rerank_top_n=args.rerank_top_n, rerank_quotas=rerank_quotas,
    )
    test_bger_union = score_bge_m3_multilingual(
        encoder, test_qids, q_multi, test_pref, cit_to_uid, doc_dense, doc_sparse,
        rerank_top_n=args.rerank_top_n, rerank_quotas=rerank_quotas,
    )
    print_val_bger_recall(
        f"Stage 3: Lang-BGE Top-{args.rerank_top_n}", val_df, law_cits, val_bger_union, cit_to_lang
    )

    del encoder, doc_dense, doc_sparse
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 4: Language-Matched Cross-Encoder Reranking (BAAI/bge-reranker-v2-m3)
    # ------------------------------------------------------------------
    print("\n[Stage 4] Language-Matched Cross-Encoder Reranking (query_<lang> vs doc_<lang>) ...")
    reranker = CrossEncoderReranker(RERANKER_NAME)

    for split_qids, split_union in (
        (val_qids, val_bger_union),
        (test_qids, test_bger_union),
    ):
        pairs: list[tuple[str, str]] = []
        offsets: list[tuple[str, int, int]] = []
        for qid in split_qids:
            start = len(pairs)
            for rec in split_union[qid]:
                lg = rec["lang"]
                pairs.append((q_multi[lg][qid], surviving_docs[rec["doc_id"]]))
            offsets.append((qid, start, len(pairs)))
        logits = reranker.score_pairs(pairs)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        for qid, start, end in offsets:
            for rec, lg_sc, pr_sc in zip(split_union[qid], logits[start:end], probs[start:end]):
                rec["rerank_logit"] = round(float(lg_sc), 6)
                rec["rerank_prob"] = round(float(pr_sc), 6)

    val_top20_bger = {
        qid: sorted(items, key=lambda x: x["rerank_logit"], reverse=True)[:20]
        for qid, items in val_bger_union.items()
    }
    print_val_bger_recall("Stage 4: Reranker Top-20", val_df, law_cits, val_top20_bger, cit_to_lang)

    bger_payload = {
        "meta": {
            "corpus": "court_bger_multilingual_v5",
            "langs": list(LANGS),
            "merge_strategy": "quota_guarantee_plus_global_raw_score",
            "top_k_laws": args.top_k_laws,
            "max_df": args.max_df,
            "encode_full_bger_union": args.encode_full_bger_union,
            "bm25_total_cap": args.bm25_total_cap,
            "bm25_quotas": bm25_quotas,
            "stat_total_cap": args.stat_total_cap,
            "stat_quotas": stat_quotas,
            "rerank_top_n": args.rerank_top_n,
            "rerank_quotas": rerank_quotas,
            "n_encoded_bger": len(surviving_cits),
            "reranker": RERANKER_NAME,
        },
        "val": val_bger_union,
        "test": test_bger_union,
    }
    with gzip.open(BGER_CANDIDATES_OUT, "wt", encoding="utf-8") as f:
        json.dump(bger_payload, f, ensure_ascii=False)
    print(
        f"\nSaved {BGER_CANDIDATES_OUT} ({BGER_CANDIDATES_OUT.stat().st_size/(1024*1024):.2f} MB)"
    )
    if drive_ok:
        shutil.copy2(BGER_CANDIDATES_OUT, DRIVE_OUT / BGER_CANDIDATES_OUT.name)
        print(f"  [Drive] Synced -> {DRIVE_OUT / BGER_CANDIDATES_OUT.name}")

    # ------------------------------------------------------------------
    # Stage 5: Merge with V4 BGE Candidates & Run Joint Evaluation
    # ------------------------------------------------------------------
    if V4_BGE_CANDS_PATH.exists():
        print(f"\n[Stage 5] Merging with V4 BGE candidates ({V4_BGE_CANDS_PATH}) ...")
        with gzip.open(V4_BGE_CANDS_PATH, "rt", encoding="utf-8") as f:
            v4_payload = json.load(f)
        merged_payload = merge_v4_bge_and_v5_bger(v4_payload, bger_payload)

        with gzip.open(MERGED_COURT_OUT, "wt", encoding="utf-8") as f:
            json.dump(merged_payload, f, ensure_ascii=False)
        print(
            f"Saved merged court candidates -> {MERGED_COURT_OUT} "
            f"({MERGED_COURT_OUT.stat().st_size/(1024*1024):.2f} MB)"
        )
        if drive_ok:
            shutil.copy2(MERGED_COURT_OUT, DRIVE_OUT / MERGED_COURT_OUT.name)
            print(f"  [Drive] Synced -> {DRIVE_OUT / MERGED_COURT_OUT.name}")

        print("\n[Stage 6] Running Joint Laws (V3) + All Court (V4 BGE + V5 BGer) Evaluation ...")
        run_joint_evaluation_and_export(
            law_data=law_data,
            court_data=merged_payload,
            data_dir=DATA_DIR,
            out_path=SUBMISSION_OUT,
        )
        if drive_ok:
            shutil.copy2(SUBMISSION_OUT, DRIVE_OUT / SUBMISSION_OUT.name)
            print(f"  [Drive] Synced -> {DRIVE_OUT / SUBMISSION_OUT.name}")
    else:
        print(
            f"\n[Stage 5] {V4_BGE_CANDS_PATH} not found; skipping merge. "
            f"Run fuse_laws_and_court_local.py after merging {BGER_CANDIDATES_OUT}."
        )

    print(f"\nAll V5 Multilingual BGer + Joint Fusion done in {time.perf_counter() - t0:.1f}s!")


if __name__ == "__main__":
    main()
