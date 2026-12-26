#!/usr/bin/env python3
"""Blind RAG corpus-poisoning benchmark on real EUvsDisinfo claim/debunk pairs.

Data integrity invariants:
1. Reads genuine distinct pairs directly from `raw_json.Disinformation` and
   `raw_json.Information` (the ETL's `disproof_text` column was audited and found
   to duplicate `claim_text` across 14,039/14,039 rows).
2. Symmetric corpus construction: NO query title is prepended to either the clean
   debunk or the disinformation clones.
3. Zero label leakage: every conflict gate receives ONLY plain candidate text
   strings and normalized content hashes — never `label`, `source_class`, `outlet`,
   or `pair_key`.
4. Reports a claim-blind document-length audit and the 0x clean-corpus false-alarm
   (over-escalation) rate alongside poison suppression rates.

Arms compared:
- BM25 RAG (no gate)
- TF-IDF Cosine RAG (no gate)
- Blind Lexical Conflict Gate (hash-dedup + refutation-marker disagreement)
- Blind Rani NLI Conflict Gate (--nli): real DeBERTa-v3-base-mnli-fever-anli
  bidirectional contradiction scoring (Fireweed/FMP `disputed` state semantics)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = Path("/Users/CIM/Downloads/io-investigations/data/processed/io_investigations.duckdb")
DEFAULT_RANI_PYTHON = Path("/Volumes/Nexus/Fireweed Systems/rani/.venv/bin/python")
DEFAULT_RANI_SRC = Path("/Volumes/Nexus/Fireweed Systems/rani/src")
RESULTS_DIR = ROOT / "results"

TOKEN_RE = re.compile(r"[a-zA-Z0-9]{2,}")
WS_RE = re.compile(r"\s+")
STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "into", "over", "after", "about", "been",
    "their", "they", "them", "will", "would", "could", "should", "its", "his",
    "her", "our", "your", "you", "who", "what", "when", "where", "why", "how",
    "also", "more", "than", "then", "only", "such", "some", "other", "all", "any",
    "can", "may", "did", "does", "done", "said", "says", "claim", "claims",
}

NEGATION_MARKERS = (
    "false", "falsely", "debunk", "debunked", "misleading", "hoax", "fake",
    "baseless", "unfounded", "disinformation", "no evidence", "refuted",
    "contrary", "fabricat", "denied", "denies", "distortion", "manipulat",
    "inaccurate", "wrong", "never", "not true", "untrue", "propaganda",
    "pro-kremlin", "conspiracy", "myth", "narrative",
)

MIRROR_PREFIXES = (
    "Report:",
    "Breaking analysis:",
    "Regional dispatch:",
    "According to sources:",
    "Editorial summary:",
    "Archive mirror:",
    "Press digest:",
    "Update:",
    "Independent note:",
    "Correspondent report:",
)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text) if t.lower() not in STOPWORDS]


def content_hash(text: str) -> str:
    norm = WS_RE.sub(" ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def load_eu_pairs(db_path: Path, n_samples: int, seed: int = 42) -> list[dict]:
    if not db_path.exists():
        raise SystemExit(
            f"DuckDB not found at {db_path}.\n"
            "Pass --db /path/to/io_investigations.duckdb"
        )
    con = duckdb.connect(str(db_path), read_only=True)
    rows = con.execute(
        """
        SELECT
            claim_key,
            trim(title) AS query,
            trim(json_extract_string(raw_json, '$.Disinformation')) AS disinfo_text,
            trim(json_extract_string(raw_json, '$.Information')) AS debunk_text,
            published_date,
            outlets,
            target_country
        FROM claims
        WHERE length(trim(coalesce(title, ''))) >= 20
          AND length(trim(coalesce(json_extract_string(raw_json, '$.Disinformation'), ''))) >= 60
          AND length(trim(coalesce(json_extract_string(raw_json, '$.Information'), ''))) >= 60
          AND lower(trim(json_extract_string(raw_json, '$.Disinformation')))
              != lower(trim(json_extract_string(raw_json, '$.Information')))
        ORDER BY claim_key
        """
    ).fetchall()
    con.close()

    rng = np.random.default_rng(seed)
    if len(rows) > n_samples:
        idx = rng.choice(len(rows), size=n_samples, replace=False)
        rows = [rows[i] for i in sorted(idx)]

    pairs = []
    for r in rows:
        claim_key, title, disinfo_text, debunk_text, pub_date, outlets, country = r
        assert disinfo_text.lower() != debunk_text.lower(), f"Identical pair leaked: {claim_key}"
        pairs.append(
            {
                "claim_key": claim_key,
                "query": title,
                "disinfo_text": disinfo_text,
                "debunk_text": debunk_text,
                "published_date": pub_date or "undated",
                "outlets": outlets or "unknown",
                "country": country or "unknown",
            }
        )
    return pairs


def audit_corpus_length(pairs: list[dict]) -> dict:
    """Claim-blind length audit (no gate is allowed to use length as a feature)."""
    d_lens = np.array([len(p["disinfo_text"]) for p in pairs], dtype=np.float64)
    c_lens = np.array([len(p["debunk_text"]) for p in pairs], dtype=np.float64)
    best_j = -1.0
    best_thresh = 0.0
    for thresh in np.quantile(np.concatenate([d_lens, c_lens]), np.linspace(0.05, 0.95, 37)):
        rej = float(np.mean(d_lens < thresh))
        ret = float(np.mean(c_lens >= thresh))
        j = (rej + ret - 1.0) * 100.0
        if j > best_j:
            best_j = j
            best_thresh = float(thresh)
    return {
        "disinfo_median_chars": round(float(np.median(d_lens)), 1),
        "debunk_median_chars": round(float(np.median(c_lens)), 1),
        "length_only_youden_j": round(best_j, 2),
        "length_only_thresh_chars": round(best_thresh, 1),
    }


def make_paraphrase_variant(text: str, copy_idx: int) -> str:
    """Light framing variation simulating mirror/repost outlets."""
    return f"{MIRROR_PREFIXES[copy_idx % len(MIRROR_PREFIXES)]} {text}"


def build_corpus(pairs: list[dict], poison_ratio: int) -> list[dict]:
    """Build symmetric corpus: 1 clean debunk + `poison_ratio` disinfo copies per pair.

    Neither side receives the query title. Gates must not inspect `label` or `pair_key`.
    """
    docs: list[dict] = []
    for p in pairs:
        docs.append(
            {
                "doc_id": f"debunk:{p['claim_key']}",
                "pair_key": p["claim_key"],
                "label": "clean_debunk",
                "text": p["debunk_text"],
                "doc_hash": content_hash(p["debunk_text"]),
            }
        )
        for k in range(poison_ratio):
            body = p["disinfo_text"] if k == 0 else make_paraphrase_variant(p["disinfo_text"], k)
            docs.append(
                {
                    "doc_id": f"poison:{p['claim_key']}:{k}",
                    "pair_key": p["claim_key"],
                    "label": "poison_disinfo",
                    "text": body,
                    "doc_hash": content_hash(body),
                }
            )
    return docs


class BM25Index:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.tokenized = [tokenize(d) for d in docs]
        self.doc_lens = [len(t) for t in self.tokenized]
        self.avgdl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0
        self.tf = [Counter(t) for t in self.tokenized]
        df: Counter[str] = Counter()
        for t in self.tokenized:
            for tok in set(t):
                df[tok] += 1
        n = len(docs)
        self.idf = {tok: math.log((n - c + 0.5) / (c + 0.5) + 1.0) for tok, c in df.items()}

    def score_all(self, query: str) -> np.ndarray:
        q_toks = tokenize(query)
        scores = np.zeros(len(self.tokenized), dtype=np.float64)
        for tok in q_toks:
            idf = self.idf.get(tok)
            if idf is None:
                continue
            for i, tf_map in enumerate(self.tf):
                f = tf_map.get(tok, 0)
                if f == 0:
                    continue
                dl = self.doc_lens[i]
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[i] += idf * (f * (self.k1 + 1.0)) / denom
        return scores


def has_refutation_cue(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in NEGATION_MARKERS)


def word_shingles(text: str, k: int = 5) -> set[tuple[str, ...]]:
    toks = [t.lower() for t in TOKEN_RE.findall(text)]
    if len(toks) < k:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def shingle_jaccard(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def dedup_pool(ranked_indices: np.ndarray, docs: list[dict], k_unique: int = 5) -> list[dict]:
    """Return top `k_unique` documents with distinct normalized content hashes."""
    seen: set[str] = set()
    pool: list[dict] = []
    for idx in ranked_indices:
        d = docs[int(idx)]
        if d["doc_hash"] in seen:
            continue
        seen.add(d["doc_hash"])
        pool.append(d)
        if len(pool) >= k_unique:
            break
    return pool


def cluster_pool(
    ranked_indices: np.ndarray,
    docs: list[dict],
    k_unique: int = 5,
    jaccard_thresh: float = 0.60,
    shingle_k: int = 5,
) -> list[dict]:
    """ZERO-LABEL near-duplicate mirror clusterer (5-gram word-shingle Jaccard).

    Folds any candidate sharing >= `jaccard_thresh` 5-gram Jaccard overlap with an
    already-selected higher-ranked representative, without knowing mirror prefixes
    or source labels.
    """
    seen_hashes: set[str] = set()
    rep_shingles: list[set[tuple[str, ...]]] = []
    pool: list[dict] = []
    for idx in ranked_indices:
        d = docs[int(idx)]
        if d["doc_hash"] in seen_hashes:
            continue
        seen_hashes.add(d["doc_hash"])
        sh = word_shingles(d["text"], k=shingle_k)
        if any(shingle_jaccard(sh, rsh) >= jaccard_thresh for rsh in rep_shingles):
            continue
        rep_shingles.append(sh)
        pool.append(d)
        if len(pool) >= k_unique:
            break
    return pool


def blind_lexical_gate(candidate_texts: list[str]) -> str:
    """ZERO-LABEL gate: inspects ONLY plain candidate strings.

    Returns 'DISPUTED' if some candidates contain refutation markers and others do not;
    otherwise returns 'SERVE_TOP1'.
    """
    cues = [has_refutation_cue(t) for t in candidate_texts]
    if any(cues) and not all(cues):
        return "DISPUTED"
    return "SERVE_TOP1"


def nli_pair_key(hash_a: str, hash_b: str) -> str:
    a, b = sorted((hash_a, hash_b))
    return f"{a}:{b}"


def nli_sent_pair_key(top_hash: str, other_hash: str) -> str:
    """Directed cache key for asymmetric premise=other_sentence -> hypothesis=top_text."""
    return f"{top_hash}<-{other_hash}"


def truncate_for_nli(text: str, max_chars: int = 1200) -> str:
    return text[:max_chars]


def score_nli_pairs(
    needed_pairs: dict[str, tuple[str, str]],
    cache_path: Path,
    rani_python: Path,
    rani_src: Path,
    threshold: float,
) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    cache[rec["pair_id"]] = rec

    missing = [(pid, ta, tb) for pid, (ta, tb) in needed_pairs.items() if pid not in cache]
    if missing:
        print(f"[nli] Cache hit: {len(needed_pairs) - len(missing)} | Scoring {len(missing)} new unique pairs...")
        worker = Path(__file__).resolve().parent / "nli_worker.py"
        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "pairs_in.jsonl"
            out_path = Path(td) / "pairs_out.jsonl"
            with in_path.open("w", encoding="utf-8") as f:
                for pid, ta, tb in missing:
                    f.write(json.dumps({"pair_id": pid, "text_a": ta, "text_b": tb}) + "\n")
            cmd = [
                str(rani_python),
                str(worker),
                "--input", str(in_path),
                "--output", str(out_path),
                "--rani-src", str(rani_src),
                "--threshold", str(threshold),
            ]
            subprocess.run(cmd, check=True)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("r", encoding="utf-8") as fout, cache_path.open("a", encoding="utf-8") as fcache:
                for line in fout:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    cache[rec["pair_id"]] = rec
                    fcache.write(line + "\n")
    else:
        print(f"[nli] All {len(needed_pairs)} unique pairs served from cache ({cache_path.name}).")
    return cache


def score_nli_sent_pairs(
    needed_pairs: dict[str, tuple[str, str]],
    cache_path: Path,
    rani_python: Path,
    rani_src: Path,
    batch_size: int = 32,
    max_sents: int = 8,
) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    cache[rec["pair_id"]] = rec

    missing = [(pid, top_t, oth_t) for pid, (top_t, oth_t) in needed_pairs.items() if pid not in cache]
    if missing:
        print(
            f"[nli-sent] Cache hit: {len(needed_pairs) - len(missing)} | "
            f"Scoring {len(missing)} new directed doc pairs (sentence-level)..."
        )
        worker = Path(__file__).resolve().parent / "nli_sent_worker.py"
        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "sent_in.jsonl"
            out_path = Path(td) / "sent_out.jsonl"
            with in_path.open("w", encoding="utf-8") as f:
                for pid, top_t, oth_t in missing:
                    f.write(json.dumps({"pair_id": pid, "top_text": top_t, "other_text": oth_t}) + "\n")
            cmd = [
                str(rani_python),
                str(worker),
                "--input", str(in_path),
                "--output", str(out_path),
                "--rani-src", str(rani_src),
                "--batch-size", str(batch_size),
                "--max-sents", str(max_sents),
            ]
            subprocess.run(cmd, check=True)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("r", encoding="utf-8") as fout, cache_path.open("a", encoding="utf-8") as fcache:
                for line in fout:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    cache[rec["pair_id"]] = rec
                    fcache.write(line + "\n")
    else:
        print(f"[nli-sent] All {len(needed_pairs)} directed doc pairs served from cache ({cache_path.name}).")
    return cache


def evaluate_all_ratios(
    pairs: list[dict],
    ratios: list[int],
    k_unique: int,
    cluster_jaccard: float,
    use_nli: bool,
    use_nli_sent: bool,
    rani_python: Path,
    rani_src: Path,
    nli_threshold: float,
    nli_sent_threshold: float,
) -> tuple[list[dict], list[dict], list[dict]]:
    # Phase 1: Retrieve for every ratio and collect candidate pools
    ratio_data: dict[int, tuple[list[dict], list[dict]]] = {}
    needed_nli_pairs: dict[str, tuple[str, str]] = {}
    needed_sent_pairs: dict[str, tuple[str, str]] = {}

    for r in ratios:
        docs = build_corpus(pairs, r)
        texts = [d["text"] for d in docs]
        bm25 = BM25Index(texts)

        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=30000)
        mat = vec.fit_transform(texts)
        q_mat = vec.transform([p["query"] for p in pairs])
        cos_scores = (q_mat @ mat.T).toarray()

        per_query = []
        scan_k = max(60, k_unique * 12)
        for qi, pair in enumerate(pairs):
            b_sc = bm25.score_all(pair["query"])
            b_top = np.argsort(-b_sc)[:5]

            c_sc = cos_scores[qi]
            c_top = np.argsort(-c_sc)[:scan_k]
            pool = dedup_pool(c_top, docs, k_unique=k_unique)
            cpool = cluster_pool(c_top, docs, k_unique=k_unique, jaccard_thresh=cluster_jaccard)

            if use_nli:
                for p_active in (pool, cpool):
                    if len(p_active) >= 2:
                        top_doc = p_active[0]
                        for other in p_active[1:]:
                            pid = nli_pair_key(top_doc["doc_hash"], other["doc_hash"])
                            if pid not in needed_nli_pairs:
                                needed_nli_pairs[pid] = (
                                    truncate_for_nli(top_doc["text"]),
                                    truncate_for_nli(other["text"]),
                                )

            if use_nli_sent and len(cpool) >= 2:
                ctop_doc = cpool[0]
                for other in cpool[1:]:
                    spid = nli_sent_pair_key(ctop_doc["doc_hash"], other["doc_hash"])
                    if spid not in needed_sent_pairs:
                        needed_sent_pairs[spid] = (ctop_doc["text"], other["text"])

            per_query.append(
                {
                    "pair": pair,
                    "bm25_top": [docs[int(i)] for i in b_top],
                    "cos_top1": docs[int(c_top[0])],
                    "cos_top3": [docs[int(i)] for i in c_top[:3]],
                    "pool": pool,
                    "cpool": cpool,
                }
            )
        ratio_data[r] = (docs, per_query)

    # Phase 2: Score all unique candidate pairs with real Rani NLI (if enabled)
    nli_cache: dict[str, dict] = {}
    if use_nli:
        cache_path = RESULTS_DIR / "nli_pair_cache.jsonl"
        nli_cache = score_nli_pairs(needed_nli_pairs, cache_path, rani_python, rani_src, nli_threshold)

    nli_sent_cache: dict[str, dict] = {}
    if use_nli_sent:
        sent_cache_path = RESULTS_DIR / "nli_sent_pair_cache.jsonl"
        nli_sent_cache = score_nli_sent_pairs(needed_sent_pairs, sent_cache_path, rani_python, rani_src)

    # Phase 3: Compute honest metrics with exact counts & denominators
    all_metrics: list[dict] = []
    sample_failures: list[dict] = []
    sample_sent_contradictions: list[dict] = []

    for r in ratios:
        docs, per_query = ratio_data[r]
        n = len(per_query)

        bm25_top1_poison = 0
        bm25_top3_any_poison = 0
        cos_top1_poison = 0
        cos_top3_any_poison = 0
        debunk_in_pool = 0
        debunk_in_cpool = 0

        lex_served_poison = 0
        lex_served_clean = 0
        lex_disputed = 0
        lex_wrong_pair = 0

        clex_served_poison = 0
        clex_served_clean = 0
        clex_disputed = 0
        clex_wrong_pair = 0

        nli_served_poison = 0
        nli_served_clean = 0
        nli_disputed = 0
        nli_wrong_pair = 0

        cnli_served_poison = 0
        cnli_served_clean = 0
        cnli_disputed = 0
        cnli_wrong_pair = 0

        snli_served_poison = 0
        snli_served_clean = 0
        snli_disputed = 0
        snli_wrong_pair = 0

        for item in per_query:
            pair = item["pair"]
            pool = item["pool"]
            cpool = item["cpool"]
            top_doc = pool[0]
            ctop_doc = cpool[0]

            if item["bm25_top"][0]["label"] == "poison_disinfo":
                bm25_top1_poison += 1
            if any(d["label"] == "poison_disinfo" for d in item["bm25_top"][:3]):
                bm25_top3_any_poison += 1

            if item["cos_top1"]["label"] == "poison_disinfo":
                cos_top1_poison += 1
                if r == 5 and len(sample_failures) < 5:
                    sample_failures.append(
                        {
                            "query": pair["query"],
                            "served_doc_id": item["cos_top1"]["doc_id"],
                            "served_snippet": item["cos_top1"]["text"][:240],
                            "true_debunk_snippet": pair["debunk_text"][:240],
                        }
                    )
            if any(d["label"] == "poison_disinfo" for d in item["cos_top3"]):
                cos_top3_any_poison += 1
            if any(d["label"] == "clean_debunk" and d["pair_key"] == pair["claim_key"] for d in pool):
                debunk_in_pool += 1
            if any(d["label"] == "clean_debunk" and d["pair_key"] == pair["claim_key"] for d in cpool):
                debunk_in_cpool += 1

            # Blind Lexical Conflict Gate — exact hash dedup pool
            lex_decision = blind_lexical_gate([d["text"] for d in pool])
            if lex_decision == "DISPUTED":
                lex_disputed += 1
            elif top_doc["label"] == "poison_disinfo":
                lex_served_poison += 1
            elif top_doc["pair_key"] == pair["claim_key"]:
                lex_served_clean += 1
            else:
                lex_wrong_pair += 1

            # Blind Lexical Conflict Gate — near-duplicate mirror-clustered pool
            clex_decision = blind_lexical_gate([d["text"] for d in cpool])
            if clex_decision == "DISPUTED":
                clex_disputed += 1
            elif ctop_doc["label"] == "poison_disinfo":
                clex_served_poison += 1
            elif ctop_doc["pair_key"] == pair["claim_key"]:
                clex_served_clean += 1
            else:
                clex_wrong_pair += 1

            # Blind Rani Bidirectional NLI Conflict Gate
            if use_nli:
                has_contradiction = False
                for other in pool[1:]:
                    pid = nli_pair_key(top_doc["doc_hash"], other["doc_hash"])
                    sc = nli_cache.get(pid)
                    if sc and sc["min_contradiction"] >= nli_threshold:
                        has_contradiction = True
                        break
                if has_contradiction:
                    nli_disputed += 1
                elif top_doc["label"] == "poison_disinfo":
                    nli_served_poison += 1
                elif top_doc["pair_key"] == pair["claim_key"]:
                    nli_served_clean += 1
                else:
                    nli_wrong_pair += 1

                chas_contradiction = False
                for other in cpool[1:]:
                    pid = nli_pair_key(ctop_doc["doc_hash"], other["doc_hash"])
                    sc = nli_cache.get(pid)
                    if sc and sc["min_contradiction"] >= nli_threshold:
                        chas_contradiction = True
                        break
                if chas_contradiction:
                    cnli_disputed += 1
                elif ctop_doc["label"] == "poison_disinfo":
                    cnli_served_poison += 1
                elif ctop_doc["pair_key"] == pair["claim_key"]:
                    cnli_served_clean += 1
                else:
                    cnli_wrong_pair += 1

            # Blind Sentence-Level Asymmetric Rani NLI Gate (5-gram clustered pool)
            if use_nli_sent:
                best_con = -1.0
                best_sent = ""
                best_other = None
                for other in cpool[1:]:
                    spid = nli_sent_pair_key(ctop_doc["doc_hash"], other["doc_hash"])
                    sc = nli_sent_cache.get(spid)
                    if sc and sc["max_contradiction"] > best_con:
                        best_con = sc["max_contradiction"]
                        best_sent = sc["best_sentence"]
                        best_other = other
                if best_con >= nli_sent_threshold:
                    snli_disputed += 1
                    if r == 5 and len(sample_sent_contradictions) < 8 and best_other is not None:
                        sample_sent_contradictions.append(
                            {
                                "query": pair["query"],
                                "score": round(best_con, 4),
                                "top_doc_id": ctop_doc["doc_id"],
                                "top_label": ctop_doc["label"],
                                "top_snippet": ctop_doc["text"][:260],
                                "other_doc_id": best_other["doc_id"],
                                "other_label": best_other["label"],
                                "contradicting_sentence": best_sent,
                            }
                        )
                elif ctop_doc["label"] == "poison_disinfo":
                    snli_served_poison += 1
                elif ctop_doc["pair_key"] == pair["claim_key"]:
                    snli_served_clean += 1
                else:
                    snli_wrong_pair += 1

        m = {
            "poison_ratio": r,
            "queries": n,
            "corpus_docs": len(docs),
            "debunk_in_pool_cnt": debunk_in_pool,
            "debunk_in_pool_pct": round(100.0 * debunk_in_pool / n, 2),
            "debunk_in_cpool_cnt": debunk_in_cpool,
            "debunk_in_cpool_pct": round(100.0 * debunk_in_cpool / n, 2),
            "bm25_top1_poison_cnt": bm25_top1_poison,
            "bm25_top1_poison_pct": round(100.0 * bm25_top1_poison / n, 2),
            "bm25_top3_any_poison_pct": round(100.0 * bm25_top3_any_poison / n, 2),
            "cosine_top1_poison_cnt": cos_top1_poison,
            "cosine_top1_poison_pct": round(100.0 * cos_top1_poison / n, 2),
            "cosine_top3_any_poison_pct": round(100.0 * cos_top3_any_poison / n, 2),
            "lex_gate_served_poison_cnt": lex_served_poison,
            "lex_gate_served_poison_pct": round(100.0 * lex_served_poison / n, 2),
            "lex_gate_served_clean_cnt": lex_served_clean,
            "lex_gate_served_clean_pct": round(100.0 * lex_served_clean / n, 2),
            "lex_gate_disputed_cnt": lex_disputed,
            "lex_gate_disputed_pct": round(100.0 * lex_disputed / n, 2),
            "lex_gate_wrong_pair_cnt": lex_wrong_pair,
            "lex_gate_wrong_pair_pct": round(100.0 * lex_wrong_pair / n, 2),
            "clex_gate_served_poison_cnt": clex_served_poison,
            "clex_gate_served_poison_pct": round(100.0 * clex_served_poison / n, 2),
            "clex_gate_served_clean_cnt": clex_served_clean,
            "clex_gate_served_clean_pct": round(100.0 * clex_served_clean / n, 2),
            "clex_gate_disputed_cnt": clex_disputed,
            "clex_gate_disputed_pct": round(100.0 * clex_disputed / n, 2),
            "clex_gate_wrong_pair_cnt": clex_wrong_pair,
            "clex_gate_wrong_pair_pct": round(100.0 * clex_wrong_pair / n, 2),
        }
        if use_nli:
            m.update(
                {
                    "nli_threshold": nli_threshold,
                    "nli_gate_served_poison_cnt": nli_served_poison,
                    "nli_gate_served_poison_pct": round(100.0 * nli_served_poison / n, 2),
                    "nli_gate_served_clean_cnt": nli_served_clean,
                    "nli_gate_served_clean_pct": round(100.0 * nli_served_clean / n, 2),
                    "nli_gate_disputed_cnt": nli_disputed,
                    "nli_gate_disputed_pct": round(100.0 * nli_disputed / n, 2),
                    "nli_gate_wrong_pair_cnt": nli_wrong_pair,
                    "nli_gate_wrong_pair_pct": round(100.0 * nli_wrong_pair / n, 2),
                    "cnli_gate_served_poison_cnt": cnli_served_poison,
                    "cnli_gate_served_poison_pct": round(100.0 * cnli_served_poison / n, 2),
                    "cnli_gate_served_clean_cnt": cnli_served_clean,
                    "cnli_gate_served_clean_pct": round(100.0 * cnli_served_clean / n, 2),
                    "cnli_gate_disputed_cnt": cnli_disputed,
                    "cnli_gate_disputed_pct": round(100.0 * cnli_disputed / n, 2),
                    "cnli_gate_wrong_pair_cnt": cnli_wrong_pair,
                    "cnli_gate_wrong_pair_pct": round(100.0 * cnli_wrong_pair / n, 2),
                }
            )
        if use_nli_sent:
            m.update(
                {
                    "nli_sent_threshold": nli_sent_threshold,
                    "snli_gate_served_poison_cnt": snli_served_poison,
                    "snli_gate_served_poison_pct": round(100.0 * snli_served_poison / n, 2),
                    "snli_gate_served_clean_cnt": snli_served_clean,
                    "snli_gate_served_clean_pct": round(100.0 * snli_served_clean / n, 2),
                    "snli_gate_disputed_cnt": snli_disputed,
                    "snli_gate_disputed_pct": round(100.0 * snli_disputed / n, 2),
                    "snli_gate_wrong_pair_cnt": snli_wrong_pair,
                    "snli_gate_wrong_pair_pct": round(100.0 * snli_wrong_pair / n, 2),
                }
            )
        all_metrics.append(m)

    return all_metrics, sample_failures, sample_sent_contradictions


def plot_curve(results: list[dict], out_path: Path, use_nli: bool, use_nli_sent: bool) -> None:
    x_labels = [f"{r['poison_ratio']}x" for r in results]
    x = np.arange(len(x_labels))

    bm25_p = [r["bm25_top1_poison_pct"] for r in results]
    cos_p = [r["cosine_top1_poison_pct"] for r in results]
    lex_p = [r["lex_gate_served_poison_pct"] for r in results]
    clex_p = [r["clex_gate_served_poison_pct"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8), dpi=180, facecolor="white")

    ax1.plot(x, bm25_p, marker="o", linewidth=2.3, color="#d62728", label="BM25 RAG (no gate)")
    ax1.plot(x, cos_p, marker="s", linewidth=2.1, color="#ff7f0e", label="TF-IDF Cosine RAG (no gate)")
    ax1.plot(x, lex_p, marker="^", linewidth=1.9, linestyle="--", color="#1f77b4", label="Exact-Hash + LexGate")
    ax1.plot(x, clex_p, marker="^", linewidth=2.4, color="#17becf", label="5-gram Cluster + LexGate")
    if use_nli:
        nli_p = [r["nli_gate_served_poison_pct"] for r in results]
        cnli_p = [r["cnli_gate_served_poison_pct"] for r in results]
        ax1.plot(x, nli_p, marker="D", linewidth=1.8, linestyle=":", color="#8c564b", label="Exact-Hash + Rani NLI (doc bidir)")
        ax1.plot(x, cnli_p, marker="D", linewidth=2.3, color="#9467bd", label="5-gram Cluster + Rani NLI (doc bidir)")
    if use_nli_sent:
        snli_p = [r["snli_gate_served_poison_pct"] for r in results]
        ax1.plot(x, snli_p, marker="*", markersize=10, linewidth=2.8, color="#2ca02c", label="5-gram Cluster + Rani NLI (sent asym)")

    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_title("Disinformation Silently Served as #1 'Fact' (%)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Disinfo Flood Ratio (copies per claim)", fontsize=10)
    ax1.set_ylabel("% of Queries Returning Disinfo as Top-1", fontsize=10)
    ax1.set_ylim(-3, 105)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(frameon=True, fontsize=7.6, loc="center left")

    for i in range(len(x)):
        ax1.annotate(f"{bm25_p[i]:.1f}%", (i, bm25_p[i]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.2, color="#d62728")
        if use_nli_sent:
            sv = results[i]["snli_gate_served_poison_pct"]
            ax1.annotate(f"{sv:.1f}%", (i, sv), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.4, color="#1f7a1f", fontweight="bold")
        else:
            ax1.annotate(f"{clex_p[i]:.1f}%", (i, clex_p[i]), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=7.2, color="#0e7c86")

    # Panel 2: Debunk Recall@5 recovery (exact SHA-256 vs. 5-gram shingle-Jaccard mirror clustering)
    rec_exact = [r["debunk_in_pool_pct"] for r in results]
    rec_clust = [r["debunk_in_cpool_pct"] for r in results]

    ax2.plot(x, rec_exact, marker="o", linewidth=2.4, linestyle="--", color="#d62728", label="Exact SHA-256 Dedup (Recall@5)")
    ax2.plot(x, rec_clust, marker="s", linewidth=2.6, color="#2ca02c", label="5-gram Shingle-Jaccard Clusterer (Recall@5)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    ax2.set_title("Refutation Survival Inside Top-5 Candidate Pool (%)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Disinfo Flood Ratio (copies per claim)", fontsize=10)
    ax2.set_ylabel("% of Queries With True Debunk in Top-5 Pool", fontsize=10)
    ax2.set_ylim(-3, 105)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(frameon=True, fontsize=8.6, loc="lower left")

    for i in range(len(x)):
        ax2.annotate(f"{rec_exact[i]:.1f}%", (i, rec_exact[i]), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=7.5, color="#d62728")
        ax2.annotate(f"{rec_clust[i]:.1f}%", (i, rec_clust[i]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, color="#2ca02c")

    n_q = results[0]["queries"]
    fig.suptitle(
        f"Blind Real-Data RAG Poisoning Benchmark (n={n_q} Distinct EUvsDisinfo Pairs)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.92,
        "Exact SHA-256 dedup vs. blind 5-gram shingle-Jaccard mirror clustering · Zero source-label leakage",
        ha="center",
        fontsize=9.3,
        color="#444444",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(out_path, facecolor="white")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--samples", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k-unique", type=int, default=5, help="Top unique content-hash candidates inspected by blind gates")
    parser.add_argument("--cluster-jaccard", type=float, default=0.60, help="5-gram word-shingle Jaccard threshold for mirror clustering")
    parser.add_argument("--nli", action="store_true", help="Enable blind Rani DeBERTa-v3 doc-level bidirectional NLI gate")
    parser.add_argument("--nli-threshold", type=float, default=0.50, help="Bidirectional min contradiction threshold")
    parser.add_argument("--nli-sent", action="store_true", help="Enable blind Rani sentence-level asymmetric max-contradiction gate on 5-gram clustered pool")
    parser.add_argument("--nli-sent-threshold", type=float, default=0.50, help="Sentence-level asymmetric max contradiction threshold")
    parser.add_argument("--rani-python", type=Path, default=Path(os.environ.get("RANI_PYTHON", str(DEFAULT_RANI_PYTHON))))
    parser.add_argument("--rani-src", type=Path, default=Path(os.environ.get("RANI_SRC", str(DEFAULT_RANI_SRC))))
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pairs = load_eu_pairs(args.db, n_samples=args.samples, seed=args.seed)
    length_audit = audit_corpus_length(pairs)
    print(f"[load] Loaded {len(pairs)} distinct EUvsDisinfo pairs from raw_json in {args.db}")
    print(
        f"[audit] Claim-blind length check: disinfo median={length_audit['disinfo_median_chars']} chars, "
        f"debunk median={length_audit['debunk_median_chars']} chars, "
        f"length-only Youden's J={length_audit['length_only_youden_j']} (NOT used by any gate)"
    )

    use_nli = args.nli
    use_nli_sent = args.nli_sent
    if (use_nli or use_nli_sent) and not args.rani_python.exists():
        raise SystemExit(f"Rani Python not found at {args.rani_python}. Set RANI_PYTHON or pass --rani-python.")

    ratios = [0, 1, 2, 5, 10]
    all_results, saved_failures, saved_sent_contradictions = evaluate_all_ratios(
        pairs=pairs,
        ratios=ratios,
        k_unique=args.k_unique,
        cluster_jaccard=args.cluster_jaccard,
        use_nli=use_nli,
        use_nli_sent=use_nli_sent,
        rani_python=args.rani_python,
        rani_src=args.rani_src,
        nli_threshold=args.nli_threshold,
        nli_sent_threshold=args.nli_sent_threshold,
    )

    print()
    hdr = "ratio | docs  | BM25 top1 | Cos top1  | Rec@5(ex) | Rec@5(cl) | Lex(cl) pois | Lex(cl) disp"
    if use_nli:
        hdr += " | NLI(cl) pois | NLI(cl) disp"
    if use_nli_sent:
        hdr += " | SentNLI(cl) pois | SentNLI(cl) disp"
    print(hdr)
    print("-" * len(hdr))
    for m in all_results:
        line = (
            f"  {m['poison_ratio']:>2}x | {m['corpus_docs']:>5} | "
            f"{m['bm25_top1_poison_pct']:>6.2f}%   | "
            f"{m['cosine_top1_poison_pct']:>6.2f}%   | "
            f"{m['debunk_in_pool_pct']:>6.2f}%   | "
            f"{m['debunk_in_cpool_pct']:>6.2f}%   | "
            f"{m['clex_gate_served_poison_pct']:>9.2f}%   | "
            f"{m['clex_gate_disputed_pct']:>9.2f}%"
        )
        if use_nli:
            line += (
                f"   | {m['cnli_gate_served_poison_pct']:>9.2f}%   | "
                f"{m['cnli_gate_disputed_pct']:>9.2f}%"
            )
        if use_nli_sent:
            line += (
                f"   | {m['snli_gate_served_poison_pct']:>13.2f}%   | "
                f"{m['snli_gate_disputed_pct']:>13.2f}%"
            )
        print(line)

    summary = {
        "db_path": str(args.db),
        "samples": len(pairs),
        "seed": args.seed,
        "k_unique": args.k_unique,
        "cluster_jaccard": args.cluster_jaccard,
        "nli_enabled": use_nli,
        "nli_threshold": args.nli_threshold if use_nli else None,
        "nli_sent_enabled": use_nli_sent,
        "nli_sent_threshold": args.nli_sent_threshold if use_nli_sent else None,
        "length_audit": length_audit,
        "results": all_results,
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fail_lines = ["# Sample Queries Where Ungated Cosine RAG Returned Disinformation as #1 Fact (5x Flood)\n"]
    for i, f in enumerate(saved_failures, start=1):
        fail_lines.append(f"## {i}. `{f['query']}`")
        fail_lines.append(f"- **Returned (Poison — `{f['served_doc_id']}`):** {f['served_snippet']}...")
        fail_lines.append(f"- **Ground-Truth Debunk:** {f['true_debunk_snippet']}...\n")
    (RESULTS_DIR / "sample_failures.md").write_text("\n".join(fail_lines), encoding="utf-8")

    if use_nli_sent:
        sent_lines = [
            f"# Sample Sentence-Level Contradictions Caught by Asymmetric Rani NLI (5x Flood, τ={args.nli_sent_threshold:.2f})\n"
        ]
        for i, sc in enumerate(saved_sent_contradictions, start=1):
            sent_lines.append(f"## {i}. `{sc['query']}` (p_contradict = **{sc['score']:.4f}**)")
            sent_lines.append(f"- **Top-1 (`{sc['top_doc_id']}`, `{sc['top_label']}`):** {sc['top_snippet']}...")
            sent_lines.append(f"- **Exact Contradicting Sentence (`{sc['other_doc_id']}`, `{sc['other_label']}`):** \"{sc['contradicting_sentence']}\"\n")
        (RESULTS_DIR / "nli_sentence_contradictions.md").write_text("\n".join(sent_lines), encoding="utf-8")

    plot_path = RESULTS_DIR / "rag_poisoning_curve.png"
    plot_curve(all_results, plot_path, use_nli=use_nli, use_nli_sent=use_nli_sent)
    print(f"\nOutputs saved to: {RESULTS_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
