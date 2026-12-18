"""STAGE 3 - Anomaly detection (Isolation Forest).
Input : feature_df, feature_cols
Output: scored_df (every reading with score + flag) and
        anomaly_result per machine = {machine_id, anomaly_flag, anomaly_score,
                                      contributing_features, timestamp}
The score is NOT a failure probability. Lower = more unusual, below 0 = flagged.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from config import (SENSOR_FEATURES, TRAIN_FRACTION, CONTAMINATION, RANDOM_STATE,
                    Z_MIN, MAX_CONTRIB)


def detect_anomalies(feature_df, feature_cols):
    df = feature_df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True).copy()
    stamps = np.sort(df["timestamp"].unique())
    cutoff = stamps[max(int(len(stamps) * TRAIN_FRACTION) - 1, 0)]
    train = df[df["timestamp"] <= cutoff]

    model = IsolationForest(n_estimators=100, contamination=CONTAMINATION,
                            random_state=RANDOM_STATE).fit(train[feature_cols])
    df["anomaly_score"] = model.decision_function(df[feature_cols])
    df["anomaly_flag"] = df["anomaly_score"] < 0

    # How far is each sensor from THIS machine's own normal (training period)?
    mu = train.groupby("machine_id")[SENSOR_FEATURES].mean().reindex(df["machine_id"]).values
    sd = train.groupby("machine_id")[SENSOR_FEATURES].std().replace(0, np.nan).reindex(df["machine_id"]).values
    z = pd.DataFrame((df[SENSOR_FEATURES].values - mu) / sd, columns=SENSOR_FEATURES).fillna(0)
    for c in SENSOR_FEATURES:
        df[f"z_{c}"] = z[c].values

    def top_features(row):
        s = row.abs().sort_values(ascending=False)
        keep = [f for f, v in s.items() if v >= Z_MIN][:MAX_CONTRIB]
        return keep or [s.index[0]]

    df["contributing_features"] = [[] for _ in range(len(df))]
    flagged = df["anomaly_flag"].values
    df.loc[flagged, "contributing_features"] = z[flagged].apply(top_features, axis=1).values
    info = {"train_cutoff": pd.Timestamp(cutoff), "train_rows": int(len(train)),
            "flag_rate": float(df["anomaly_flag"].mean())}
    return df, info


def get_anomaly_results(scored_df, as_of=None):
    """Latest reading of every machine at or before `as_of`."""
    df = scored_df if as_of is None else scored_df[scored_df["timestamp"] <= pd.Timestamp(as_of)]
    last = df.sort_values("timestamp").groupby("machine_id").tail(1)
    return [{"machine_id": r.machine_id, "anomaly_flag": bool(r.anomaly_flag),
             "anomaly_score": round(float(r.anomaly_score), 4),
             "contributing_features": list(r.contributing_features),
             "timestamp": r.timestamp} for r in last.itertuples()]
