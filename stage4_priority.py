"""STAGE 4 - Maintenance priority (rule engine).
Input : anomaly_result, recent flags, criticality, past failure count
Output: priority_result = {machine_id, priority_score, priority_level, reasons}
The score only RANKS machines for inspection. It is not a failure probability.
"""
import pandas as pd
from config import (RECENT_WINDOW, SEVERE_SCORE, STRONG_SCORE, PRIORITY_HIGH,
                    PRIORITY_MEDIUM, CRITICALITY_POINTS)


def calculate_priority(anomaly, recent_flags, criticality, incident_count):
    score, flagged = anomaly["anomaly_score"], anomaly["anomaly_flag"]
    severity = min(max(-score, 0) / abs(SEVERE_SCORE), 1) * 30 if flagged else 0
    persistence = (sum(recent_flags) / len(recent_flags) * 20) if recent_flags else 0
    crit_pts = CRITICALITY_POINTS.get(criticality, 10)
    incident_pts = min(incident_count * 5, 20)
    total = round(severity + persistence + crit_pts + incident_pts)

    if not flagged and not any(recent_flags):          # healthy now: never above Low
        total = min(total, PRIORITY_MEDIUM - 1)
    if flagged and criticality == "High" and score <= STRONG_SCORE:   # safety rule
        total = max(total, PRIORITY_HIGH)

    level = "High" if total >= PRIORITY_HIGH else "Medium" if total >= PRIORITY_MEDIUM else "Low"
    return {"machine_id": anomaly["machine_id"], "priority_score": int(total),
            "priority_level": level,
            "reasons": [f"Latest anomaly score {score} ({'flagged' if flagged else 'not flagged'})",
                        f"{sum(recent_flags)} of the last {len(recent_flags)} readings flagged",
                        f"Business criticality: {criticality}",
                        f"Past failures on record: {incident_count}"]}


def compute_priorities(anomaly_results, scored_df, maintenance_df, as_of=None):
    as_of = pd.Timestamp(as_of) if as_of is not None else scored_df["timestamp"].max()
    hist = scored_df[scored_df["timestamp"] <= as_of].sort_values("timestamp")
    crit = hist.groupby("machine_id")["business_criticality"].last()
    fails = maintenance_df[(maintenance_df["record_type"] == "Failure")
                           & (maintenance_df["event_timestamp"] <= as_of)]
    fail_count = fails.groupby("machine_id").size()
    flags = hist.groupby("machine_id")["anomaly_flag"].apply(lambda s: s.tail(RECENT_WINDOW).tolist())
    return [calculate_priority(a, flags[a["machine_id"]], crit[a["machine_id"]],
                               int(fail_count.get(a["machine_id"], 0))) for a in anomaly_results]
