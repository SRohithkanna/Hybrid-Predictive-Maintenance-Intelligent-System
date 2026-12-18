# Hybrid Predictive Maintenance Intelligence System

A decision-support prototype for factory maintenance, built for the HCL Elite Engineers GenAI Hackathon. It reads machine sensor data, flags abnormal behaviour, ranks which machines to inspect first, retrieves relevant engineering knowledge, and generates an explainable recommendation. An engineer reviews every decision.

> The anomaly score shows how unusual a reading is. It is **not** a failure probability.

## Features

- **Anomaly detection:** Isolation Forest on 6 sensor readings plus 24-hour moving averages, with the most deviating sensors listed for each alert
- **Priority ranking:** transparent rule engine using anomaly severity, persistence, machine criticality and failure history
- **Knowledge retrieval:** TF-IDF and cosine similarity over engineering documents, with document IDs preserved
- **Grounded recommendations:** Gemini receives a compact evidence package and can only cite retrieved documents; a rule-based fallback runs if Gemini is unavailable
- **Dashboard:** Factory Overview, Machine Monitoring, Machine Investigation and Maintenance Recommendations
- **Human review:** engineers can confirm, reject or flag alerts; decisions are saved to `outputs/human_review.csv`

## Architecture

| Stage | File | Technology | Output |
|---|---|---|---|
| 1. Data ingestion | `stage1_ingest.py` | Python, Pandas | `sensor_df`, `maintenance_df`, `docs_text` |
| 2. Data processing | `stage2_process.py` | Pandas, NumPy | `clean_sensor_df`, `clean_maintenance_df`, `feature_df` |
| 3. Anomaly detection | `stage3_anomaly.py` | scikit-learn (Isolation Forest) | `anomaly_result` |
| 4. Maintenance priority | `stage4_priority.py` | Python rules | `priority_result` |
| 5. Knowledge retrieval | `stage5_retrieval.py` | TF-IDF, cosine similarity | `retrieved_docs` |
| 6. Explanation | `stage6_llm.py` | Gemini API | `llm_result` |
| 7. Dashboard | `app.py` | Streamlit, Plotly | Interactive app |

No database, Docker, microservices, LangChain or vector database. Data lives in CSV/TXT files and in-memory Python objects.

## Project structure

```
.
├── app.py                  # Streamlit dashboard (stage 7)
├── pipeline.py             # connects the stages
├── config.py               # settings and thresholds
├── stage1_ingest.py ... stage6_llm.py
├── test_pipeline.py        # tests for each stage and end to end
├── data/                   # input files (see below)
├── outputs/                # saved human reviews
├── requirements.txt
├── .env.example
└── README.md
```

## Setup (Windows PowerShell)

```powershell
git clone <your-repo-url>
cd <repo-folder>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If activation is blocked, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

### Data files

Place these in `data/`:

- `01_machine_sensor_history.csv`
- `02_maintenance_and_incidents.csv`
- `03_engineering_knowledge_corpus.txt`

The app runs without the text corpus, but no documents will be retrieved.

### Gemini API key (optional)

```powershell
copy .env.example .env
```

Edit `.env` and set `GEMINI_API_KEY`. Never commit `.env`. Without a key, the app shows a template recommendation instead of a Gemini one.

## Run

```powershell
python test_pipeline.py
streamlit run app.py
```

## How it works

1. **Clean the data.** Remove duplicate rows, fill missing readings from each machine's earlier values, and add 24-hour moving averages for temperature and vibration.
2. **Detect anomalies.** Train an Isolation Forest on the older half of the timeline and score every reading. Sensors far from a machine's own normal are listed as contributing features.
3. **Rank machines.** Score out of 100 from severity (30), persistence over the last 10 readings (20), business criticality (30) and past failures (20). 70 or more is High, 40 to 69 Medium, below 40 Low.
4. **Retrieve evidence.** Build a query from the abnormal sensors and machine type, then return the top matching engineering documents.
5. **Explain.** Gemini writes a summary, possible causes, inspection actions, cited sources and uncertainty. Unknown document IDs are removed from its answer.

## Validation

On a time-based hold-out (the newer half of the data), flagged readings appeared in the 72 hours before each of the 39 recorded failures. The flag rate was about 99% in those windows and under 2% elsewhere.

These are retrospective results on a single, apparently simulated dataset. They show an early-warning signal, not proven real-world performance or failure prediction.

## Limitations

- Priority weights are engineering judgement, not learned from labelled outcomes
- Contributing features come from z-scores and show deviation, not proven cause
- TF-IDF matches words rather than meaning
- The Isolation Forest `contamination` setting is an assumption and needs tuning on real data

## Possible improvements

- Embedding-based or hybrid retrieval
- SHAP explanations, or a temporal model such as an LSTM autoencoder
- Calibrating priority weights once labelled failure data is available
- Drift monitoring and scheduled retraining

