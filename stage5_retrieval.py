"""STAGE 5 - Knowledge retrieval (TF-IDF + cosine similarity).
Input : docs_text, an anomaly_result and the machine's details
Output: retrieved_docs = [{document_id, content, similarity}]
"""
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from config import TOP_K, MIN_SIMILARITY

# Column names mean nothing to TF-IDF, so translate them to plain engineering words.
FEATURE_WORDS = {
    "temperature_c": "temperature overheating heat",
    "vibration_mm_s": "vibration bearing looseness imbalance",
    "pressure_psi": "pressure leak seal",
    "rpm": "speed rpm drive",
    "motor_current_a": "motor current electrical load",
    "load_fraction": "load overload",
}
_HEADER = re.compile(r"^\s*(?:(?i:document\s*id|doc\s*id|id)\s*[:=]\s*)?[\[\(]?([A-Z]{2,6}[-_]\d{1,5})[\]\)]?\s*[:.\-\u2013\u2014]?\s*(.*)$")


def parse_documents(docs_text):
    """Keep the document IDs found in the file. If no IDs exist, split on blank lines (PARA-001...)."""
    docs, cur_id, cur = [], None, []
    for line in docs_text.splitlines():
        m = _HEADER.match(line)
        if m:
            if cur_id:
                docs.append({"document_id": cur_id, "content": " ".join(cur).strip()})
            cur_id, cur = m.group(1), [m.group(2)]
        elif cur_id and line.strip():
            cur.append(line.strip())
    if cur_id:
        docs.append({"document_id": cur_id, "content": " ".join(cur).strip()})
    if len(docs) >= 2:
        return [d for d in docs if d["content"]]
    paras = [p.strip() for p in re.split(r"\n\s*\n", docs_text) if p.strip()]
    return [{"document_id": f"PARA-{i:03d}", "content": p} for i, p in enumerate(paras, 1)]


def build_index(docs):
    if not docs:
        return None
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    return {"docs": docs, "vectorizer": vec, "matrix": vec.fit_transform([d["content"] for d in docs])}


def build_query(anomaly, machine_type, past_components):
    words = [FEATURE_WORDS.get(f, f) for f in anomaly["contributing_features"]]
    return " ".join(words + [machine_type] + list(past_components))


def retrieve(query, index, top_k=TOP_K, min_similarity=MIN_SIMILARITY):
    if index is None or not query.strip():
        return []
    sims = cosine_similarity(index["vectorizer"].transform([query]), index["matrix"]).ravel()
    order = sims.argsort()[::-1][:top_k]
    return [{"document_id": index["docs"][i]["document_id"],
             "content": index["docs"][i]["content"],
             "similarity": round(float(sims[i]), 4)} for i in order if sims[i] >= min_similarity]
