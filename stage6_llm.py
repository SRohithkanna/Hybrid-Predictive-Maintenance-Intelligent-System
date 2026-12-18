"""STAGE 6 - Explanation and recommendation (Gemini, with a safe fallback).
Input : anomaly_result, priority_result, maintenance history, retrieved_docs
Output: llm_result = {condition_summary, possible_causes, recommended_actions,
                      evidence_sources, uncertainty, source}
Rules: key from environment (GEMINI_API_KEY), Gemini may only cite retrieved document IDs,
       a human always reviews the decision.
"""
import json
import os
from config import GEMINI_MODEL

KEYS = ["condition_summary", "possible_causes", "recommended_actions", "evidence_sources", "uncertainty"]
HUMAN_NOTE = "This is decision support only; a maintenance engineer must review before any action."
SCORE_NOTE = "The anomaly score shows how unusual a reading is; it is not a failure probability."


def build_evidence(anomaly, priority, history_df, retrieved_docs, machine_info):
    hist = history_df.sort_values("event_timestamp").tail(5)
    return {
        "machine": machine_info,
        "anomaly": {k: anomaly[k] for k in ("anomaly_flag", "anomaly_score", "contributing_features")},
        "priority": {"level": priority["priority_level"], "score": priority["priority_score"],
                     "reasons": priority["reasons"]},
        "maintenance_history": [
            {"date": str(r.event_timestamp.date()), "type": r.record_type, "component": r.component,
             "severity": r.severity, "note": r.technician_observation} for r in hist.itertuples()],
        "retrieved_documents": [{"document_id": d["document_id"], "content": d["content"][:600]}
                                for d in retrieved_docs],
    }


def _prompt(evidence):
    return ("You are a maintenance assistant. Use ONLY the evidence below. Do not invent facts, "
            "readings or document IDs. Cite only IDs listed under retrieved_documents. "
            "If the evidence is weak, say so in 'uncertainty'. The anomaly score is not a failure probability.\n"
            "Reply with JSON only, with keys: condition_summary (string), possible_causes (list of strings), "
            "recommended_actions (list of inspection actions), evidence_sources (list of document IDs), "
            "uncertainty (string).\n\nEVIDENCE:\n" + json.dumps(evidence, default=str))


def fallback_result(evidence, reason):
    a, p = evidence["anomaly"], evidence["priority"]
    docs = evidence["retrieved_documents"]
    feats = ", ".join(a["contributing_features"]) or "none"
    causes = [f"{d['document_id']}: {d['content'][:160]}" for d in docs] or \
             ["Insufficient evidence in the knowledge base to suggest causes."]
    return {
        "condition_summary": (f"{evidence['machine']['machine_id']} has {p['level']} maintenance priority "
                              f"(score {p['score']}). Anomaly flagged: {a['anomaly_flag']}. Sensors deviating: {feats}."),
        "possible_causes": causes,
        "recommended_actions": [f"Inspect the machine focusing on: {feats}.",
                                "Review the referenced engineering documents and recent maintenance notes.",
                                HUMAN_NOTE],
        "evidence_sources": [d["document_id"] for d in docs],
        "uncertainty": f"{SCORE_NOTE} Template result used ({reason}).",
        "source": "fallback",
    }


def _validate(data, evidence):
    if not isinstance(data, dict) or any(k not in data for k in KEYS):
        raise ValueError("response is missing required keys")
    allowed = {d["document_id"] for d in evidence["retrieved_documents"]}
    cited = [s for s in data["evidence_sources"] if s in allowed]
    removed = len(data["evidence_sources"]) - len(cited)
    data["evidence_sources"] = cited
    for k in ("possible_causes", "recommended_actions"):
        if isinstance(data[k], str):
            data[k] = [data[k]]
    data["uncertainty"] = str(data["uncertainty"]) + " " + SCORE_NOTE
    if removed:
        data["uncertainty"] += f" ({removed} unknown document reference(s) removed.)"
    data["recommended_actions"] = list(data["recommended_actions"]) + [HUMAN_NOTE]
    data["source"] = "gemini"
    return data


def generate_recommendation(evidence):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return fallback_result(evidence, "GEMINI_API_KEY not set")
    try:
        from google import genai
        client = genai.Client(api_key=key)
        resp = client.models.generate_content(
            model=GEMINI_MODEL, contents=_prompt(evidence),
            config={"response_mime_type": "application/json", "temperature": 0.2})
        text = resp.text.strip().removeprefix("```json").removesuffix("```").strip()
        return _validate(json.loads(text), evidence)
    except Exception as exc:                      # any failure -> still show something useful
        return fallback_result(evidence, f"Gemini unavailable: {type(exc).__name__}")
