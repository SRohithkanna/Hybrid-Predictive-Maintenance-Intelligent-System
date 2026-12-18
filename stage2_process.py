"""STAGE 2 - Data processing.
Input : sensor_df, maintenance_df
Output: clean_sensor_df, clean_maintenance_df, feature_df, feature_cols
"""
import pandas as pd
from config import SENSOR_FEATURES, AVG_FEATURES, ROLL_WINDOW


def clean_sensor(sensor_df):
    df = sensor_df.drop_duplicates().copy()                      # exact duplicate rows
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)
    # Missing values: carry the machine's previous reading forward (uses only the past),
    # then fall back to the machine median, then the overall median.
    df[SENSOR_FEATURES] = df.groupby("machine_id")[SENSOR_FEATURES].ffill()
    for c in SENSOR_FEATURES:
        df[c] = df[c].fillna(df.groupby("machine_id")[c].transform("median")).fillna(df[c].median())
    return df


def clean_maintenance(maintenance_df):
    df = maintenance_df.drop_duplicates().copy()
    df["event_timestamp"] = pd.to_datetime(df["event_timestamp"])
    df["technician_id"] = df["technician_id"].fillna("Unknown") if "technician_id" in df else "Unknown"
    return df.sort_values(["machine_id", "event_timestamp"]).reset_index(drop=True)


def add_features(clean_sensor_df):
    df = clean_sensor_df.copy()
    for c in AVG_FEATURES:
        df[f"{c}_avg"] = df.groupby("machine_id")[c].transform(
            lambda s: s.rolling(ROLL_WINDOW, min_periods=1).mean())
    feature_cols = SENSOR_FEATURES + [f"{c}_avg" for c in AVG_FEATURES]
    return df, feature_cols


def process(sensor_df, maintenance_df):
    clean_sensor_df = clean_sensor(sensor_df)
    clean_maintenance_df = clean_maintenance(maintenance_df)
    feature_df, feature_cols = add_features(clean_sensor_df)
    return clean_sensor_df, clean_maintenance_df, feature_df, feature_cols
