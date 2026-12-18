"""Glue code: runs stages 1-3 once, and stages 4-6 for a chosen time and machine."""
import pandas as pd
from config import DATA_DIR
from stage1_ingest import load_data
from stage2_process import process
from stage3_anomaly import detect_anomalies, get_anomaly_results
from stage4_priority import compute_priorities
from stage5_retrieval import parse_documents, build_index, build_query, retrieve
from stage6_llm import build_evidence, generate_recommendation


def run_pipeline(data_dir=DATA_DIR):
    sensor_df, maintenance_df, docs_text = load_data(data_dir)
    _, clean_maint, feature_df, feature_cols = process(sensor_df, maintenance_df)
    scored_df, info = detect_anomalies(feature_df, feature_cols)
    docs = parse_documents(docs_text) if docs_text.strip() else []
    info["n_docs"] = len(docs)
    return {"scored_df": scored_df, "maintenance_df": clean_maint, "docs": docs, "info": info}


def overview(scored_df, maintenance_df, as_of):
    """One row per machine at `as_of`: stage 3 + stage 4 results joined with machine details."""
    anomalies = get_anomaly_results(scored_df, as_of)
    priorities = compute_priorities(anomalies, scored_df, maintenance_df, as_of)
    a = pd.DataFrame(anomalies)
    p = pd.DataFrame(priorities)
    meta = (scored_df[scored_df["timestamp"] <= pd.Timestamp(as_of)]
            .groupby("machine_id").last()[["plant", "machine_type", "business_criticality"]].reset_index())
    out = a.merge(p, on="machine_id").merge(meta, on="machine_id")
    return out.sort_values("priority_score", ascending=False).reset_index(drop=True)


def recommend(machine_id, row, maintenance_df, docs_index):
    """Stages 5 + 6 for one machine. `row` is that machine's row from overview()."""
    anomaly = {k: row[k] for k in ("machine_id", "anomaly_flag", "anomaly_score", "contributing_features")}
    priority = {k: row[k] for k in ("machine_id", "priority_score", "priority_level", "reasons")}
    hist = maintenance_df[(maintenance_df["machine_id"] == machine_id)
                          & (maintenance_df["event_timestamp"] <= pd.Timestamp(row["timestamp"]))]
    failed = hist[hist["record_type"] == "Failure"]["component"].unique().tolist()
    query = build_query(anomaly, row["machine_type"], failed)
    retrieved = retrieve(query, docs_index)
    evidence = build_evidence(anomaly, priority, hist, retrieved,
                              {"machine_id": machine_id, "machine_type": row["machine_type"],
                               "plant": row["plant"], "criticality": row["business_criticality"]})
    return retrieved, evidence, generate_recommendation(evidence), query
