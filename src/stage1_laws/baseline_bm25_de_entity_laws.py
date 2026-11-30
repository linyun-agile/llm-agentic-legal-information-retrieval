"""V0.6: Dedicated Legal Proper-Noun / Entity Indexes + BM25 over laws_de.csv.

Builds three specialized legal-entity indexes on top of BM25-Word+Char4:
  1. CitationEntityIndex: exact & article-level index of Swiss statute citations
     (e.g., "Art. 221 Abs. 1 lit. b StPO" -> "Art. 221 Abs. 1 StPO",
      "Art. 41 OR" -> "Art. 41 Abs. 1 OR", "Art. 38 und 39 OR" -> both).
  2. LawCodeEntityIndex: index of law code abbreviations (ZGB, OR, StPO, StGB,
     ZPO, SchKG, IPRG, IVG, UVG, ATSG, SVG, KKG, PrHG, MSchG, UWG, ...) and
     their full German statute names.
  3. LegalTermBM25: dedicated BM25 index over German capitalized legal nouns &
     compounds present in laws_de.csv (filtering out generic structural/date
     words and automatically dropping fictional person/company/city names),
     with higher weight on statute titles/headings.

Evaluates ablations on both:
  - val_de (10 German-translated queries from queries_de.csv)
  - train.csv (1,139 native German queries, to verify generalization without overfitting)

Generates submission_bm25_de_entity_laws.csv on test.csv.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_bm25_laws import (
    BM25_B,
    BM25_K1,
    DATA_DIR,
    TOP_N_CANDIDATES,
    FastBM25,
    build_law_texts,
    fold_ascii,
    light_stem,
    tokenize_word_and_char4,
)
from eval_metrics import evaluate_ranked_predictions, sweep_top_k

QUERIES_DE_PATH = Path("queries_de.csv")

# Generic structural/date capitalized words in Swiss statutes (not domain-specific legal terms)
GENERIC_CAP_STOPWORDS = frozenset(
    {
        "verordnung", "bundesgesetz", "abschnitt", "kapitel", "titel", "teil", "artikel",
        "bestimmungen", "schlussbestimmungen", "uebergangsbestimmungen", "allgemeine",
        "allgemeinen", "besondere", "besonderen", "schweizerischen", "schweizerische",
        "schweizerisches", "eidgenoessischen", "eidgenoessische", "kantons", "kanton",
        "kantone", "kantonen", "bund", "bundes", "bundesrat", "bundesrates", "schweiz",
        "januar", "februar", "maerz", "april", "mai", "juni", "juli", "august",
        "september", "oktober", "november", "dezember",
        "erster", "zweiter", "dritter", "vierter", "fuenfter", "sechster", "siebenter",
        "achter", "neunter", "zehnter", "erste", "zweite", "dritte", "vierte",
        "absatz", "ziffer", "buchstabe", "anhang", "beilage", "fassung", "inkrafttreten",
        "aenderung", "ergaenzung", "aufhebung", "grundsaetze", "grundsatz", "zweck",
        "gegenstand", "geltungsbereich", "begriffe", "begriff", "anforderungen",
        "jahr", "jahre", "jahren", "monat", "monate", "monaten", "tag", "tage", "tagen",
        "person", "personen", "datum", "zeit", "zeitpunkt", "fall", "faelle", "faellen",
        "frage", "fragen", "grund", "gruende", "gruenden", "sinne", "rahmen", "weise",
        "umstaenden", "hinblick", "teil", "teile", "teilen", "betrag", "betraege",
        "chf", "eur", "usd", "franken", "euro", "dollar", "herr", "herrn", "frau",
    }
)

# Full German statute name / distinctive phrase -> Swiss law code abbreviation
STATUTE_NAME_TO_CODE: dict[str, str] = {
    "zivilgesetzbuch": "ZGB",
    "obligationenrecht": "OR",
    "strafprozessordnung": "StPO",
    "strafgesetzbuch": "StGB",
    "zivilprozessordnung": "ZPO",
    "schuldbetreibung": "SchKG",
    "betreibungsregister": "SchKG",
    "konkursbegehren": "SchKG",
    "rechtsvorschlag": "SchKG",
    "rechtsoeffnung": "SchKG",
    "internationalen privatrechts": "IPRG",
    "internationales privatrecht": "IPRG",
    "invalidenversicherung": "IVG",
    "unfallversicherung": "UVG",
    "unfallversicherer": "UVG",
    "berufskrankheit": "UVG",
    "alters- und hinterlassenenversicherung": "AHVG",
    "ausgleichskasse": "AHVG",
    "strassenverkehrsgesetz": "SVG",
    "konsumkreditgesetz": "KKG",
    "produktehaftpflicht": "PrHG",
    "markenschutzgesetz": "MSchG",
    "unlauteren wettbewerb": "UWG",
    "unlauterer wettbewerb": "UWG",
    "lauterkeitsrecht": "UWG",
    "urheberrecht": "URG",
    "bundesverfassung": "BV",
    "bundesgerichtsgesetz": "BGG",
    "jugendstrafprozessordnung": "JStPO",
    "jugendstrafgesetz": "JStG",
    "lugano-uebereinkommen": "LugÜ",
    "lugano": "LugÜ",
    "bauhandwerkerpfandrecht": "ZGB",
    "eheschutz": "ZGB",
    "erwachsenenschutz": "ZGB",
    "kindesschutz": "ZGB",
    "gueterrecht": "ZGB",
    "testament": "ZGB",
    "erblasser": "ZGB",
    "erbverzicht": "ZGB",
    "schuldbrief": "ZGB",
    "untersuchungshaft": "StPO",
    "kollusionsgefahr": "StPO",
    "zwangsmassnahmengericht": "StPO",
    "amtsfuehrung": "StGB",
}

CAP_NOUN_RE = re.compile(r"\b[A-ZÄÖÜ][a-zäöüß]{3,}\b")
CODE_TOKEN_RE = re.compile(r"\b[A-ZÄÖÜ][A-Za-zÄÖÜ]{1,10}\b")

# Matches explicit citations like:
#   "Art. 221 Abs. 1 lit. b StPO"
#   "Art. 17 IVG"
#   "Art. 398 Abs. 3 OR"
#   "Art. 38 und 39 OR"
EXPLICIT_CIT_RE = re.compile(
    r"\bArt(?:s)?\.?\s*"
    r"(\d+[a-z]?)"
    r"(?:\s*(?:und|and|,)\s*(\d+[a-z]?))?"
    r"(?:\s+Abs\.?\s*(\d+[a-z]?))?"
    r"(?:\s+(?:lit\.|Ziff\.)\s*[a-z0-9]+)?"
    r"\s+([A-ZÄÖÜ][A-Za-zÄÖÜ0-9]{1,10})\b"
)

# Parse corpus citation strings like "Art. 221 Abs. 1 StPO" or "Art. 41 OR"
CORPUS_CIT_RE = re.compile(
    r"^Art\.\s*(\d+[a-z]?)(?:\s+Abs\.\s*(\d+[a-z]?))?\s+(.+)$"
)


class CitationEntityIndex:
    """Exact & article-level index over laws_de.csv citation strings."""

    def __init__(self, citations: list[str], valid_codes: set[str]):
        self.valid_codes = valid_codes
        # (code, art_num, abs_num_or_none) -> list[doc_id]
        self.exact_map: dict[tuple[str, str, str | None], list[int]] = defaultdict(list)
        # (code, art_num) -> list[doc_id]
        self.art_map: dict[tuple[str, str], list[int]] = defaultdict(list)

        for doc_id, cit in enumerate(citations):
            m = CORPUS_CIT_RE.match(cit.strip())
            if not m:
                continue
            art_num, abs_num, code = m.group(1), m.group(2), m.group(3).strip()
            self.exact_map[(code, art_num, abs_num)].append(doc_id)
            self.art_map[(code, art_num)].append(doc_id)

    def extract_and_score(self, query: str) -> tuple[dict[int, float], list[str]]:
        """Return {doc_id: boost_score} and list of matched explicit citation strings."""
        hits: dict[int, float] = defaultdict(float)
        matched_strs: list[str] = []

        for m in EXPLICIT_CIT_RE.finditer(query):
            art1, art2, abs_num, code = m.group(1), m.group(2), m.group(3), m.group(4)
            if code not in self.valid_codes:
                continue
            matched_strs.append(m.group(0))
            arts = [art1] + ([art2] if art2 else [])
            for art in arts:
                if abs_num:
                    # Exact article + paragraph match gets highest boost
                    for d in self.exact_map.get((code, art, abs_num), []):
                        hits[d] = max(hits[d], 1.0)
                    # Sibling paragraphs of the same explicitly cited article get smaller boost
                    for d in self.art_map.get((code, art), []):
                        hits[d] = max(hits[d], 0.35)
                else:
                    # Article without Abs. specified: check exact (no Abs.) and Abs. 1 / siblings
                    exact_docs = self.exact_map.get((code, art, None), [])
                    abs1_docs = self.exact_map.get((code, art, "1"), [])
                    all_docs = self.art_map.get((code, art), [])
                    for d in exact_docs:
                        hits[d] = max(hits[d], 1.0)
                    for d in abs1_docs:
                        hits[d] = max(hits[d], 0.90)
                    for d in all_docs:
                        # Prefer earlier paragraphs slightly
                        hits[d] = max(hits[d], 0.55)
        return dict(hits), matched_strs


class LawCodeEntityIndex:
    """Maps Swiss law code abbreviations & full German statute names to doc_ids."""

    def __init__(self, citations: list[str]):
        self.code_to_docs: dict[str, np.ndarray] = {}
        tmp: dict[str, list[int]] = defaultdict(list)
        for doc_id, cit in enumerate(citations):
            parts = cit.strip().split()
            if parts:
                code = parts[-1]
                tmp[code].append(doc_id)
        for code, doc_ids in tmp.items():
            self.code_to_docs[code] = np.asarray(doc_ids, dtype=np.int32)
        # Only treat alphabetic/mixed-case Swiss law codes (len>=2, not pure numbers) as code entities
        self.valid_codes = {
            c for c in self.code_to_docs.keys() if len(c) >= 2 and any(ch.isalpha() for ch in c)
        }

    def extract_codes(self, query: str) -> dict[str, float]:
        """Return {law_code: confidence_weight} extracted from query."""
        found: dict[str, float] = {}
        # 1. Explicit abbreviation tokens (e.g., StPO, ZGB, OR, SchKG, IVG)
        for tok in CODE_TOKEN_RE.findall(query):
            if tok in self.valid_codes:
                found[tok] = max(found.get(tok, 0.0), 1.0)
        # 2. Full German statute name / legal domain phrases
        q_folded = fold_ascii(query)
        for phrase, code in STATUTE_NAME_TO_CODE.items():
            if code in self.valid_codes and phrase in q_folded:
                found[code] = max(found.get(code, 0.0), 0.7)
        return found


def tokenize_legal_nouns(text: str) -> list[str]:
    """Extract German capitalized legal nouns & compounds (excluding generic/date words).

    Fictional person/company/place names in queries automatically receive 0 hits
    because they don't exist in the laws_de.csv postings dictionary.
    """
    out: list[str] = []
    for raw in CAP_NOUN_RE.findall(text):
        norm = fold_ascii(raw)
        if len(norm) < 4 or norm in GENERIC_CAP_STOPWORDS:
            continue
        stem = light_stem(norm)
        if stem in GENERIC_CAP_STOPWORDS:
            continue
        out.append(stem)
        # Also add exact folded compound noun for high-precision legal compound match
        if len(norm) >= 8 and norm != stem:
            out.append("=" + norm)
    return out


def build_weighted_legal_noun_docs(laws_df: pd.DataFrame) -> list[str]:
    """Repeat title twice so legal terms in statute headings carry stronger TF."""
    titles = laws_df["title"].fillna("").astype(str).tolist()
    texts = laws_df["text"].fillna("").astype(str).tolist()
    return [f"{t}\n{t}\n{txt}" for t, txt in zip(titles, texts)]


def rrf_fuse_and_boost(
    base_ranked: dict[str, list[int]],
    term_ranked: dict[str, list[int]],
    queries: list[str],
    qids: list[str],
    citations: list[str],
    cit_index: CitationEntityIndex,
    code_index: LawCodeEntityIndex,
    w_base: float = 1.0,
    w_term: float = 0.7,
    w_code: float = 0.012,
    w_cit: float = 0.06,
    rrf_k: int = 60,
    top_n: int = TOP_N_CANDIDATES,
) -> dict[str, list[str]]:
    """Combine base BM25-Word+Char4, dedicated LegalTermBM25, LawCode boost, and Citation index."""
    # Precompute doc_id -> code for O(1) lookup
    doc_codes = [c.strip().split()[-1] if c.strip() else "" for c in citations]
    out: dict[str, list[str]] = {}

    for qid, qtext in zip(qids, queries):
        scores: dict[int, float] = defaultdict(float)

        # 1. Base BM25-Word+Char4 RRF
        if w_base > 0:
            for rank, doc_id in enumerate(base_ranked[qid], start=1):
                scores[doc_id] += w_base / (rrf_k + rank)

        # 2. Dedicated Legal-Term (Proper Noun) BM25 RRF
        if w_term > 0:
            for rank, doc_id in enumerate(term_ranked[qid], start=1):
                scores[doc_id] += w_term / (rrf_k + rank)

        # 3. Law-Code Entity boost (applied to candidate pool)
        if w_code > 0:
            q_codes = code_index.extract_codes(qtext)
            if q_codes:
                for doc_id in list(scores.keys()):
                    c = doc_codes[doc_id]
                    if c in q_codes:
                        scores[doc_id] += w_code * q_codes[c]

        # 4. Explicit Citation Entity index (adds/boosts directly matched articles)
        if w_cit > 0:
            cit_hits, _ = cit_index.extract_and_score(qtext)
            for doc_id, strength in cit_hits.items():
                scores[doc_id] += w_cit * strength

        ranked_ids = sorted(scores.keys(), key=lambda d: scores[d], reverse=True)[:top_n]
        out[qid] = [citations[d] for d in ranked_ids]
    return out


def search_doc_ids(
    model: FastBM25, queries: list[str], qids: list[str], top_n: int = 300
) -> dict[str, list[int]]:
    """FastBM25 search returning integer doc_ids for downstream RRF fusion."""
    t0 = time.perf_counter()
    ranked: dict[str, list[int]] = {}
    scores = np.zeros(model.n_docs, dtype=np.float32)

    for qid, qtext in zip(qids, queries):
        scores.fill(0.0)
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
        ranked[str(qid)] = [int(j) for j in idx if scores[j] > 0]

    elapsed = time.perf_counter() - t0
    print(f"  Scored {len(queries):,} queries in {elapsed:.2f}s ({elapsed/max(len(queries),1)*1000:.1f} ms/query)")
    return ranked


def main():
    print(f"DATA_DIR={DATA_DIR} | QUERIES_DE_PATH={QUERIES_DE_PATH}")
    laws_df = pd.read_csv(DATA_DIR / "laws_de.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    q_de_df = pd.read_csv(QUERIES_DE_PATH)
    de_map = dict(zip(q_de_df["query_id"].astype(str), q_de_df["query_de"].astype(str)))

    citations = laws_df["citation"].astype(str).tolist()
    law_citation_set = set(citations)

    val_qids = val_df["query_id"].astype(str).tolist()
    val_queries_de = [de_map[qid] for qid in val_qids]

    train_qids = train_df["query_id"].astype(str).tolist()
    train_queries = train_df["query"].astype(str).tolist()

    test_qids = test_df["query_id"].astype(str).tolist()
    test_queries_de = [de_map[qid] for qid in test_qids]

    # Build the 3 dedicated entity indexes + base BM25-Word+Char4 index
    print("\n[1/4] Building LawCodeEntityIndex & CitationEntityIndex ...")
    code_index = LawCodeEntityIndex(citations)
    cit_index = CitationEntityIndex(citations, code_index.valid_codes)
    print(
        f"  Law codes={len(code_index.valid_codes):,} | "
        f"Exact citation keys={len(cit_index.exact_map):,} | "
        f"Article keys={len(cit_index.art_map):,}"
    )

    print("\n[2/4] Building Dedicated LegalTermBM25 (German Legal Nouns/Compounds) ...")
    noun_docs = build_weighted_legal_noun_docs(laws_df)
    term_model = FastBM25(
        tokenizer=tokenize_legal_nouns,
        k1=BM25_K1,
        b=BM25_B,
        min_df=2,
        max_df_ratio=0.4,
    ).fit(noun_docs)

    print("\n[3/4] Building Base BM25-Word+Char4 ...")
    law_texts = build_law_texts(laws_df)
    base_model = FastBM25(
        tokenizer=tokenize_word_and_char4,
        k1=BM25_K1,
        b=BM25_B,
        min_df=2,
        max_df_ratio=0.5,
    ).fit(law_texts)

    # Save a compact inspection summary of extracted legal entities for val_de & test_de
    entity_report = []
    for split, qids_s, qtexts_s in [("val", val_qids, val_queries_de), ("test", test_qids, test_queries_de)]:
        for qid, qt in zip(qids_s, qtexts_s):
            cit_hits, cit_strs = cit_index.extract_and_score(qt)
            codes = code_index.extract_codes(qt)
            # Keep only legal nouns that actually exist in laws_de.csv index, sorted by highest IDF
            nouns = sorted(
                {t for t in tokenize_legal_nouns(qt) if t in term_model.idf and not t.startswith("=")},
                key=lambda t: term_model.idf[t],
                reverse=True,
            )[:12]
            entity_report.append(
                {
                    "split": split,
                    "query_id": qid,
                    "explicit_citations": cit_strs,
                    "matched_citation_docs": len(cit_hits),
                    "law_codes": codes,
                    "top_legal_nouns": nouns,
                }
            )
    Path("legal_entities_extracted.json").write_text(
        json.dumps(entity_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nSaved extracted entity inspection file: legal_entities_extracted.json")

    # Precompute base & legal-term candidate lists (top 300) for val_de and train
    print("\n[4/4] Scoring val_de & train with Base BM25 and LegalTermBM25 ...")
    val_base = search_doc_ids(base_model, val_queries_de, val_qids, top_n=300)
    val_term = search_doc_ids(term_model, val_queries_de, val_qids, top_n=300)

    train_base = search_doc_ids(base_model, train_queries, train_qids, top_n=300)
    train_term = search_doc_ids(term_model, train_queries, train_qids, top_n=300)

    # Ablation configurations
    configs = [
        ("A. Base BM25-Word+Char4 (V0.5)", 1.0, 0.0, 0.0, 0.0),
        ("D1. Base + LawCode (no LegalTerm)", 1.0, 0.0, 0.012, 0.0),
        ("D2. Base + LegalTerm + LawCode", 1.0, 0.7, 0.012, 0.0),
        ("E1. Base + LawCode + Citation (no LegalTerm)", 1.0, 0.0, 0.012, 0.06),
        ("E2. Base + LegalTerm + LawCode + Citation", 1.0, 0.7, 0.012, 0.06),
    ]

    rows = []
    best_cfg = None
    best_val_f1 = -1.0
    best_k = 5

    for name, w_b, w_t, w_c, w_cit in configs:
        val_ranked = rrf_fuse_and_boost(
            val_base, val_term, val_queries_de, val_qids, citations,
            cit_index, code_index, w_base=w_b, w_term=w_t, w_code=w_c, w_cit=w_cit,
        )
        val_k, val_m = sweep_top_k(
            val_df, val_ranked, ks=(3, 5, 8, 10, 15, 20),
            law_citation_set=law_citation_set, name=f"{name} [VAL-DE]",
        )

        train_ranked = rrf_fuse_and_boost(
            train_base, train_term, train_queries, train_qids, citations,
            cit_index, code_index, w_base=w_b, w_term=w_t, w_code=w_c, w_cit=w_cit,
        )
        train_m = evaluate_ranked_predictions(
            train_df, train_ranked, top_k=5,
            law_citation_set=law_citation_set, name=f"{name} [TRAIN K=5]", verbose=False,
        )

        rows.append(
            {
                "config": name,
                "val_k": val_k,
                "val_f1": val_m["macro_f1"],
                "val_law_f1": val_m["law_f1"],
                "val_r20": val_m["recall@20"],
                "val_r100": val_m["recall@100"],
                "val_law_r100": val_m["law_recall@100"],
                "train_f1@5": train_m["macro_f1"],
                "train_law_f1@5": train_m["law_f1"],
                "train_law_r100": train_m["law_recall@100"],
            }
        )

        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_k = val_k
            best_cfg = (name, w_b, w_t, w_c, w_cit)

    print(f"\n{'=' * 95}")
    print("ABLATION SUMMARY (laws_de.csv | val_de & train)")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    assert best_cfg is not None
    bname, wb, wt, wc, wcit = best_cfg
    print(f"\n>>> Best config: {bname} | top_k={best_k} | val_de Macro F1={best_val_f1:.4f}")

    # Generate test submission with best config
    print(f"\nScoring test.csv (German-translated, {len(test_df)} queries) ...")
    test_base = search_doc_ids(base_model, test_queries_de, test_qids, top_n=300)
    test_term = search_doc_ids(term_model, test_queries_de, test_qids, top_n=300)
    test_ranked = rrf_fuse_and_boost(
        test_base, test_term, test_queries_de, test_qids, citations,
        cit_index, code_index, w_base=wb, w_term=wt, w_code=wc, w_cit=wcit,
    )
    sub = pd.DataFrame(
        {
            "query_id": test_qids,
            "predicted_citations": [";".join(test_ranked[qid][:best_k]) for qid in test_qids],
        }
    )
    sub_path = Path("submission_bm25_de_entity_laws.csv")
    sub.to_csv(sub_path, index=False)
    print(f"Saved {sub_path} with shape={sub.shape}")
    print(sub.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
