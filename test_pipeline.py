"""Run: python test_pipeline.py   - tests every stage on its own, then end to end."""
import pandas as pd
from pipeline import run_pipeline, overview
from stage1_ingest import load_data
from stage2_process import process
from stage4_priority import calculate_priority
from stage5_retrieval import parse_documents, build_index, retrieve
from stage6_llm import generate_recommendation, _validate, fallback_result


def test_stage1_2():
    s, m, _ = load_data()
    cs, cm, fdf, cols = process(s, m)
    assert not cs.duplicated().any() and cs[["temperature_c", "vibration_mm_s"]].isna().sum().sum() == 0
    assert "temperature_c_avg" in fdf.columns and len(cols) == 8
    print("stage 1-2 ok:", len(s), "->", len(cs), "rows")


def test_stage4_rules():
    a = {"machine_id": "X", "anomaly_flag": False, "anomaly_score": 0.1, "contributing_features": []}
    assert calculate_priority(a, [False] * 10, "High", 4)["priority_level"] == "Low"      # healthy => Low
    b = {"machine_id": "X", "anomaly_flag": True, "anomaly_score": -0.12, "contributing_features": ["rpm"]}
    assert calculate_priority(b, [True] * 6 + [False] * 4, "High", 2)["priority_level"] == "High"
    print("stage 4 ok")


def test_stage5():
    text = "DOC-001 Bearing vibration looseness inspect mounting.\nDOC-002 Coolant temperature overheating check fan."
    docs = parse_documents(text)
    assert [d["document_id"] for d in docs] == ["DOC-001", "DOC-002"]
    top = retrieve("vibration bearing", build_index(docs))
    assert top[0]["document_id"] == "DOC-001" and retrieve("anything", None) == []
    print("stage 5 ok")


def test_stage6_guards():
    ev = {"machine": {"machine_id": "M"}, "anomaly": {"anomaly_flag": True, "anomaly_score": -0.1,
          "contributing_features": ["rpm"]}, "priority": {"level": "High", "score": 80, "reasons": []},
          "maintenance_history": [], "retrieved_documents": [{"document_id": "DOC-001", "content": "x"}]}
    out = _validate({"condition_summary": "s", "possible_causes": ["c"], "recommended_actions": ["a"],
                     "evidence_sources": ["DOC-001", "DOC-999"], "uncertainty": "u"}, ev)
    assert out["evidence_sources"] == ["DOC-001"]                    # invented reference removed
    assert fallback_result(ev, "test")["source"] == "fallback"
    print("stage 6 guards ok")


def test_end_to_end():
    r = run_pipeline()
    as_of = r["scored_df"]["timestamp"].max()
    ov = overview(r["scored_df"], r["maintenance_df"], as_of)
    assert len(ov) == 80 and ov["priority_level"].isin(["High", "Medium", "Low"]).all()
    print("end to end ok:", ov["priority_level"].value_counts().to_dict())


if __name__ == "__main__":
    for t in (test_stage1_2, test_stage4_rules, test_stage5, test_stage6_guards, test_end_to_end):
        t()
    print("ALL TESTS PASSED")
