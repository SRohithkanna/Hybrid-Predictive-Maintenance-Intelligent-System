"""STAGE 7 - Streamlit dashboard: Overview, Monitoring, Investigation, Recommendations."""
from datetime import datetime
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from config import OUTPUT_DIR, SENSOR_FEATURES
from pipeline import run_pipeline, overview, recommend
from stage5_retrieval import build_index

st.set_page_config(page_title="Predictive Maintenance Intelligence", layout="wide")
COLORS = {"High": "#d62728", "Medium": "#ff9f1c", "Low": "#2ca02c"}


@st.cache_data(show_spinner="Running stages 1-3 (ingest, process, anomaly detection)...")
def load_pipeline():
    return run_pipeline()


@st.cache_resource
def get_index(n_docs):
    return build_index(load_pipeline()["docs"])


data = load_pipeline()
scored, maint, info = data["scored_df"], data["maintenance_df"], data["info"]
index = get_index(info["n_docs"])

# ---------------- sidebar ----------------
st.sidebar.title("Controls")
test_times = sorted(scored[scored["timestamp"] > info["train_cutoff"]]["timestamp"].unique())
busiest = scored[scored["timestamp"] > info["train_cutoff"]].groupby("timestamp")["anomaly_flag"].sum().idxmax()
as_of = st.sidebar.select_slider("View data up to", options=test_times,
                                 value=busiest, format_func=lambda t: str(pd.Timestamp(t))[:16])
st.sidebar.caption("Starts at the busiest moment of the scoring period. Slide right for the latest data.")
ov = overview(scored, maint, as_of)
plants = st.sidebar.multiselect("Plant", sorted(ov["plant"].unique()), default=sorted(ov["plant"].unique()))
types = st.sidebar.multiselect("Machine type", sorted(ov["machine_type"].unique()),
                               default=sorted(ov["machine_type"].unique()))
view = ov[ov["plant"].isin(plants) & ov["machine_type"].isin(types)]
machine = st.sidebar.selectbox("Machine", view["machine_id"].tolist() or ov["machine_id"].tolist())
st.sidebar.caption(f"Model trained on readings up to {str(info['train_cutoff'])[:16]}. "
                   f"Knowledge documents loaded: {info['n_docs']}.")
row = ov[ov["machine_id"] == machine].iloc[0]

st.title("Hybrid Predictive Maintenance Intelligence System")
st.caption("Decision support only. Anomaly scores show how unusual a reading is, not the probability of failure. "
           "A maintenance engineer makes the final decision.")
tab1, tab2, tab3, tab4 = st.tabs(["Factory Overview", "Machine Monitoring",
                                  "Machine Investigation", "Maintenance Recommendations"])

# ---------------- 1. overview ----------------
with tab1:
    c = st.columns(5)
    c[0].metric("Machines", len(view))
    for col, lvl in zip(c[1:4], ["High", "Medium", "Low"]):
        col.metric(f"{lvl} priority", int((view["priority_level"] == lvl).sum()))
    c[4].metric("Flagged now", int(view["anomaly_flag"].sum()))
    cnt = view.groupby(["plant", "priority_level"]).size().reset_index(name="machines")
    st.plotly_chart(px.bar(cnt, x="plant", y="machines", color="priority_level", color_discrete_map=COLORS,
                           category_orders={"priority_level": ["High", "Medium", "Low"]},
                           title="Priority level by plant"), width="stretch")
    st.subheader("Machines ranked by maintenance priority")
    show = view[["machine_id", "plant", "machine_type", "business_criticality", "priority_score",
                 "priority_level", "anomaly_flag", "anomaly_score", "contributing_features"]].copy()
    show["contributing_features"] = show["contributing_features"].apply(", ".join)
    st.dataframe(show, width="stretch", hide_index=True)

# ---------------- 2. monitoring ----------------
with tab2:
    st.subheader(f"Sensor monitoring: {machine}")
    chosen = st.multiselect("Sensors", SENSOR_FEATURES, default=["temperature_c", "vibration_mm_s", "motor_current_a"])
    hist = scored[(scored["machine_id"] == machine) & (scored["timestamp"] <= pd.Timestamp(as_of))]
    if chosen:
        fig = make_subplots(rows=len(chosen), cols=1, shared_xaxes=True, subplot_titles=chosen)
        for i, f in enumerate(chosen, 1):
            fig.add_trace(go.Scatter(x=hist["timestamp"], y=hist[f], mode="lines", name=f, showlegend=False), row=i, col=1)
            bad = hist[hist["anomaly_flag"]]
            fig.add_trace(go.Scatter(x=bad["timestamp"], y=bad[f], mode="markers", name="flagged",
                                     marker=dict(color="red", size=7), showlegend=(i == 1)), row=i, col=1)
        fig.update_layout(height=230 * len(chosen), margin=dict(t=40, b=10))
        st.plotly_chart(fig, width="stretch")
    sc = px.line(hist, x="timestamp", y="anomaly_score", title="Anomaly score over time (below 0 = flagged)")
    sc.add_hline(y=0, line_dash="dash", line_color="red")
    st.plotly_chart(sc, width="stretch")

# ---------------- 3. investigation ----------------
with tab3:
    st.subheader(f"Investigation: {machine}")
    a, b = st.columns(2)
    with a:
        st.markdown(f"**Priority:** {row['priority_level']} (score {row['priority_score']})")
        for r_ in row["reasons"]:
            st.write("- " + r_)
        st.write(f"**Latest reading:** {str(row['timestamp'])[:16]}")
        st.write(f"**Contributing sensors:** {', '.join(row['contributing_features']) or 'none'}")
    with b:
        last = hist.iloc[-1]
        z = pd.DataFrame({"sensor": SENSOR_FEATURES, "std_from_normal": [last[f"z_{f}"] for f in SENSOR_FEATURES]})
        st.plotly_chart(px.bar(z, x="std_from_normal", y="sensor", orientation="h",
                               title="Latest reading vs this machine's normal (std)"), width="stretch")
    st.markdown("**Maintenance history**")
    mh = maint[(maint["machine_id"] == machine) & (maint["event_timestamp"] <= pd.Timestamp(as_of))]
    st.dataframe(mh.sort_values("event_timestamp", ascending=False)[
        ["event_timestamp", "record_type", "component", "severity", "downtime_hours", "status",
         "technician_observation"]].head(10), width="stretch", hide_index=True)

# ---------------- 4. recommendations ----------------
with tab4:
    st.subheader(f"Recommendation: {machine}")
    key = f"rec_{machine}_{as_of}"
    if st.button("Generate recommendation"):
        st.session_state[key] = recommend(machine, row, maint, index)
    if key in st.session_state:
        retrieved, evidence, llm, query = st.session_state[key]
        if llm["source"] == "fallback":
            st.info("Gemini was not used, so this is a template result built from the evidence.")
        st.markdown(f"**Condition summary**\n\n{llm['condition_summary']}")
        st.markdown("**Possible causes**")
        for x in llm["possible_causes"]:
            st.write("- " + str(x))
        st.markdown("**Recommended inspection actions**")
        for x in llm["recommended_actions"]:
            st.write("- " + str(x))
        st.markdown("**Evidence sources:** " + (", ".join(llm["evidence_sources"]) or "none"))
        st.markdown(f"**Uncertainty:** {llm['uncertainty']}")
        with st.expander(f"Retrieved documents ({len(retrieved)})  |  search query: {query}"):
            if not retrieved:
                st.write("No relevant documents. Check that data/03_engineering_knowledge_corpus.txt exists.")
            for d in retrieved:
                st.markdown(f"**{d['document_id']}** (similarity {d['similarity']})")
                st.write(d["content"])
        st.markdown("**Human review**")
        decision = st.radio("Engineer decision", ["Confirm - inspect", "False alarm", "Needs more data"], horizontal=True)
        note = st.text_input("Note (optional)")
        if st.button("Save review"):
            OUTPUT_DIR.mkdir(exist_ok=True)
            path = OUTPUT_DIR / "human_review.csv"
            rec = pd.DataFrame([{"saved_at": datetime.now().isoformat(timespec="seconds"), "machine_id": machine,
                                 "as_of": str(pd.Timestamp(as_of)), "priority": row["priority_level"],
                                 "decision": decision, "note": note}])
            rec.to_csv(path, mode="a", header=not path.exists(), index=False)
            st.success(f"Saved to {path.name}")
