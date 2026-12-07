# Retail Manager AI Assistant (AIGW201 Coursework)

An MVP chatbot that helps a retail manager. It can:

1. **Chat in English** and remember the conversation (follow-up questions work).
2. **Analyse sales data** (e.g. "What were total sales last month?", "Top 5 countries by revenue?").
3. **Run ML models** (customer segments, churn prediction, next-month revenue forecast).

The LLM decides by itself when to call a Python tool (**function calling**), runs it, and explains the result.

> Status: Step 7 of 10 (LangGraph agent). Sections marked _TODO_ are filled in by later steps.

---

## 1. Architecture

```
 Laptop (Windows)                                   Kaggle notebook (free GPU)
+------------------------------------+            +-------------------------+
| Streamlit UI  (app.py)             |            | Ollama server           |
|   -> LangGraph agent (src/agent)   |  HTTPS     |   model: qwen2.5:7b     |
|        - SqliteSaver memory        | ---------> |   port 11434            |
|        - tools (src/tools)         |  (ngrok    | ngrok tunnel            |
|             -> models/*.joblib     |   tunnel)  |                         |
+------------------------------------+            +-------------------------+
```

- **LLM served locally with Ollama** (no paid API). Ollama runs on a Kaggle GPU VM and is reached through an ngrok URL, so the laptop only runs the light UI.
- **Agent**: LangGraph + `ChatOllama`, with persistent chat memory in SQLite.
- **ML models** are trained in Kaggle notebooks and saved as `.joblib` files in `models/`.

## 2. Dataset

**Online Retail II** (UCI Machine Learning Repository, also mirrored on Kaggle): about 1 million transactions of a UK online gift retailer, Dec 2009 to Dec 2011.
Columns: `Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country`.

Why this dataset: it supports both business questions (sales, products, countries) and ML tasks on customers (segmentation, churn, forecasting).

- Source: Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D (CC BY 4.0)
- Kaggle mirror used by the notebooks: [Online Retail II UCI](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci)
- EDA: [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb), with figures in `report/figures/` and numbers in `report/eda_summary.json`. Key numbers:
  - 1,067,371 raw rows; 996,305 (93%) kept after basic cleaning; 5,833 customers.
  - 22.8% of rows have no Customer ID (13.5% of revenue); 3.2% exact duplicates; 1.8% cancellations.
  - The UK brings 85% of revenue; the top 20% of customers bring 77%; November is the peak month.
  - Churn (no purchase in the next 90 days) at the 1 Sep 2011 cutoff: 50% of 4,313 customers.
  - Seasonal-naive monthly forecast ("same month last year"): MAPE 8.7%, the baseline to beat.
- Dates: the data ends on 9 Dec 2011, so the assistant treats that date as "today" when a question says "last month" or "this year".

The raw file is **not** stored in git. To run anything locally, put it in `data/raw/`.

## 3. Project structure

```
AIGW201/
├── app.py                 # Streamlit chat UI (Step 8)
├── src/
│   ├── config.py          # settings from .env (URLs, paths)
│   ├── pipeline/          # ingestion, cleaning, features, transforms (Step 3)
│   ├── models/            # segmentation, churn, forecast + save/load (Step 4)
│   ├── viz.py             # shared chart style for report figures
│   ├── tools/             # 6 functions the LLM can call: sales analysis + the 3 ML models (Step 5)
│   └── agent/             # LangGraph agent + memory (Step 7)
├── notebooks/             # Kaggle notebooks: EDA, training, Ollama server
├── models/                # trained .joblib models
├── data/                  # raw + processed data (git-ignored)
├── tests/                 # pytest tests
├── report/                # report figures and final PDF
├── requirements.txt       # app dependencies (pinned)
├── requirements-dev.txt   # + pytest, ruff, ipykernel
└── .env.example           # template for your .env (no secrets)
```

## 4. Setup (Windows, Python 3.11)

```powershell
# 1. Create and activate a virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements-dev.txt

# 3. Create your .env from the template, then edit it
copy .env.example .env

# 4. Check everything works
pytest
```

If PowerShell blocks `Activate.ps1`, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## 5. Notebooks (run on Kaggle)

| Notebook | Purpose | Kaggle settings |
|---|---|---|
| `01_eda.ipynb` | Data quality, sales, customers, churn and forecast checks; saves report figures | Input: Online Retail II UCI; CPU; internet off |
| `02_train_models.ipynb` | Clones this repo, runs the pipeline, trains and evaluates the 3 models, saves `.joblib` files, metrics and figures (`aigw201_outputs.zip`) | Input: Online Retail II UCI; CPU; **internet on**; secret `GITHUB_TOKEN` attached |
| `03_ollama_server.ipynb` | Installs Ollama, downloads `qwen2.5:7b`, tests tool calling and GPU use, and opens a token-protected ngrok HTTPS URL for the laptop | **GPU T4 x2**; **internet on**; secrets `NGROK_AUTHTOKEN`, `OLLAMA_API_TOKEN` (+ optional `NGROK_DOMAIN`) |

To run a notebook: on Kaggle choose **Create > New Notebook**, then **File > Import Notebook** and upload the `.ipynb` file. Add the dataset with **Add Input**, then **Run All**. Outputs (figures, JSON) appear under `/kaggle/working`, where you can download them.

## 6. Running the system

**One-time setup**

1. Create a free account at [ngrok.com](https://ngrok.com). Copy your authtoken (dashboard → *Your Authtoken*) and, optionally, your free domain (dashboard → *Domains*, e.g. `your-name.ngrok-free.dev`).
2. Make a random API token on the laptop: `.venv\Scripts\python -c "import secrets; print(secrets.token_hex(32))"`.
3. In Kaggle → *Add-ons → Secrets*, add `NGROK_AUTHTOKEN`, `OLLAMA_API_TOKEN` (the random token) and optionally `NGROK_DOMAIN`.
4. In `.env` on the laptop, set `OLLAMA_API_TOKEN` to the same random token.

**Each time**

1. On Kaggle, run `notebooks/03_ollama_server.ipynb` (GPU T4 x2, internet on, the secrets attached). It prints the **Public URL**.
2. Put that URL in `.env` as `OLLAMA_BASE_URL` (with `NGROK_DOMAIN` set, it never changes).
3. Check the connection: `python -m src.agent.llm` should print two `OK` lines (model found, tool call works).
4. _TODO (Step 8):_ `streamlit run app.py`.

Security: ngrok refuses any request without `Authorization: Bearer <OLLAMA_API_TOKEN>` before it reaches Kaggle, and Ollama itself only listens on `127.0.0.1` inside the notebook. Stop the Kaggle session after the demo to save GPU quota (about 30 hours a week).

## 7. Data pipeline

Code: `src/pipeline/`. Run it with:

```powershell
python -m src.pipeline.run                     # finds the raw file in data/raw/
python -m src.pipeline.run --input data/raw/online_retail_II.csv --output data/processed
```

| Stage | Module | What it does |
|---|---|---|
| 1. Ingestion | `ingest.py` | Reads the CSV or Excel file, maps every known column name to snake_case, and sets types (codes as text, dates as datetime, nullable customer ID). |
| 2. Cleaning | `clean.py` | In order: drop exact duplicates; remove cancellations **and the purchase each one reverses** (same customer, product and quantity, latest earlier purchase); drop bad-debt adjustments; drop non-product codes (postage, fees); drop quantity or price <= 0. Then give each stock code one description (fills gaps), use plain country names (EIRE -> Ireland), and add `revenue`. Every step's row count goes into `cleaning_report.json`. |
| 3. Features | `features.py` | **RFM** per customer for segmentation. **Churn snapshots**: at each cutoff date, 9 features from the 365 days before it (recency, frequency, spend, products, tenure, gap between orders, last-90-day orders and spend, UK flag) plus the label "no purchase in the next 90 days". **Monthly sales** with empty months filled and the partial last month flagged. |
| 4. Transformation | `transform.py` | `log1p` and `StandardScaler` for skewed numeric features (inside the saved model pipeline), plus a **time-based split**: train on earlier cutoffs, test on the latest one. |

Outputs in `data/processed/`: `transactions.parquet`, `rfm.parquet`, `churn.parquet`, `monthly.parquet`, `cleaning_report.json`.

Large wholesale orders are real purchases, so they are kept; the log transform handles their skew. Rows without a Customer ID stay in sales totals but are left out of customer features.

## 8. ML models and results

Code: `src/models/`, trained in `notebooks/02_train_models.ipynb` (on Kaggle).

| Task | Models | How it is evaluated |
|---|---|---|
| Customer segmentation | RFM, then `log1p` + `StandardScaler`, then KMeans; k from 2 to 8 compared with the elbow method and silhouette score, best silhouette in 3 to 6 chosen; clusters named from their centres (Champions, At-risk, Hibernating, ...) | Silhouette score, segment profiles |
| Churn classification | Logistic Regression vs Random Forest vs XGBoost, each tuned with `GridSearchCV` (5-fold `GroupKFold` by customer, scored by ROC-AUC) | Trained on monthly snapshots Dec 2010 to Jun 2011, tested on the unseen 1 Sep 2011 snapshot: accuracy, precision, recall, F1, ROC-AUC, confusion matrix; SHAP for explanations |
| Revenue forecast (stretch) | Poisson regression on daily revenue with calendar features (trend, weekday, month, Christmas break), added up per month | Backtest on Sep, Oct and Nov 2011 vs the "same month last year" baseline (MAPE) |

Saved files in `models/`: `segmentation.joblib`, `churn_model.joblib`, `forecast_model.joblib` (each a dict with the fitted scikit-learn pipeline and its metadata) and `metrics.json`.

### Results (Kaggle run of commit `55944d3`; full numbers in `models/metrics.json`, charts in `report/figures/11-19`)

**Segmentation:** k = 4 (silhouette 0.363). k = 2 scores higher (0.439) but two groups are too coarse to act on.

| Segment | Customers | Median days since last order | Median orders | Median spend | Share of revenue |
|---|---|---|---|---|---|
| Champions | 1,168 (20%) | 16 | 13 | £4,905 | 73% |
| At-risk big spenders | 1,469 (25%) | 178 | 4 | £1,447 | 17% |
| Promising newcomers | 1,231 (21%) | 23 | 3 | £715 | 6% |
| Hibernating | 1,971 (34%) | 400 | 1 | £269 | 4% |

**Churn:** trained on 29,816 snapshot rows (Dec 2010 to Jun 2011), tested on the 4,316 customers active at 1 Sep 2011.

| Model | CV ROC-AUC | Test ROC-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.783 | 0.767 | 0.656 | 0.832 | 0.733 | 0.695 |
| Random Forest | 0.789 | 0.774 | 0.654 | 0.846 | 0.738 | 0.696 |
| **XGBoost (chosen)** | **0.790** | 0.767 | 0.623 | 0.922 | 0.744 | 0.680 |

- The model is chosen on cross-validation ROC-AUC, so the test set stays unseen. The three models are within 0.01 of each other, so the features matter more than the algorithm.
- XGBoost catches 92% of the customers who really churn, but 38% of the customers it flags do come back. The training snapshots have more churn (64%) than the test snapshot (50%), because the 90 days after 1 Sep fall in the Christmas season. For a retention campaign, missing a churner costs more than one extra offer, so this trade-off is acceptable.
- Top churn drivers (mean |SHAP|): number of orders, days since the last order, total spend.

**Revenue forecast (stretch):** backtest MAPE 6.7% for the model vs 6.5% for "same month last year". The model wins in November (1.2% vs 2.8% error), the baseline wins in September and October. With only two years of history the simple baseline is hard to beat. The model's advantage is that it can finish a partial month: December 2011 = £445K already sold + £508K expected = **£953K**; January 2012 = **£626K**.
The model is kept as it is and the tie is reported honestly. So the chatbot never presents one exact number: the forecast tool adds a likely range (the 6.7% average backtest error, applied to the days still to come), which gives December 2011 £919K to £987K and January 2012 £584K to £668K.

_TODO (Step 10): public download link for the models._

## 9. Function calling (tools)

Code: `src/tools/`. Each tool is a plain Python function, wrapped as a LangChain `StructuredTool` with a typed (pydantic) argument schema in `src/tools/registry.py`. The LLM sees each tool's name, description and JSON schema, and decides when to call it.

| Tool | Type | What it answers | Main arguments |
|---|---|---|---|
| `sales_summary` | Data analysis | Revenue, orders, customers, units and average order value for a period, compared with the previous period and the same period last year | `period`, `country` |
| `sales_trend` | Data analysis | Revenue and orders per month, week or day, with the highest and lowest point | `period`, `country`, `granularity` |
| `top_performers` | Data analysis | Top products, countries or customers | `category`, `period`, `n`, `country`, `metric` |
| `customer_segments` | ML (KMeans) | Overview of the segments with suggested actions, the segment of given customers, or one segment's top customers | `customer_ids`, `segment` |
| `churn_risk` | ML (XGBoost + SHAP) | Churn probability and the main reasons for given customers, or the customers most worth saving | `customer_ids`, `segment`, `top_n`, `rank_by` |
| `revenue_forecast` | ML (Poisson regression) | Revenue for this month and the next 1 or 2 months, with a likely range, vs last year | `months` |

How the tools are designed for a small (7B) model:

- **Periods in plain words:** `last_month`, `this_year`, `2011-Q3`, `Nov 2011`, `2011-09-01 to 2011-11-30`, and more. Relative words count back from 9 Dec 2011, the last day in the data. A partial period is flagged and compared like for like (1-9 Dec 2011 vs 1-9 Nov 2011).
- **Small answers:** each tool returns a compact JSON dict (under about 2,000 characters), with notes that stop the model from over-reading the numbers (for example, guest orders have no customer ID).
- **Errors the model can fix:** an unknown country, segment or period comes back as `{"error": "..."}` with a hint such as "Did you mean: Germany?". The chat does not crash.
- **Chaining:** `top_performers` returns `customer_id` values that `churn_risk` and `customer_segments` accept. Example: "Who were our top 5 customers this year, and are any of them likely to leave?" calls `top_performers(category="customer", period="this_year")`, then `churn_risk(customer_ids=[...])`.
- **Business-friendly ML output:** churn lists rank predicted churners by value at risk (probability x last-12-month spend), and every customer comes with the 2 features that raise their risk most (SHAP), in plain words.
- Data and models load once (`src/tools/store.py`); the first call takes a few seconds.

### The agent (`src/agent/`)

```
START -> agent (LLM) --tool calls?--> tools (ToolNode) -> agent -> ... --no tool calls--> END
```

- **LLM:** `ChatOllama` (qwen2.5:7b, temperature 0, 16k context) bound to the 6 tools. It decides by itself whether to answer or to call tools, and can call several tools in a row (chaining).
- **System prompt** (`prompts.py`): the data ends on 9 Dec 2011, so that day is "today"; every number must come from a tool; forecasts are given with their likely range; answers are short and written for a manager.
- **Memory:** LangGraph's `SqliteSaver` stores each conversation (thread) in `data/memory.sqlite`, so follow-up questions work and a conversation survives a restart. Before each LLM call, the history is trimmed to the latest turns that fit the context window; the current question and its tool results are always kept.
- **Safety nets:** a failing tool returns an error message to the LLM instead of crashing; a question that needs more than about 5 rounds of tool calls stops with a polite message.
- **Try it in the terminal:** `python -m src.agent` (tool calls are printed before each answer).
- **Evaluation:** `python -m src.agent.evaluate` asks 14 fixed manager questions (11 conversations, including follow-ups and a typo) to the live model and checks the tools, the arguments and the facts in the answers. Results go to `report/agent_eval.md`.

_TODO (Step 7, live run): evaluation results and an example tool-call trace._

## 10. Tests and demo

_TODO (Step 9):_ `pytest` results and demo GIF.

## 11. Notes on version matching

The ML libraries in `requirements.txt` (pandas, numpy, scikit-learn, xgboost, shap, joblib, pyarrow) are pinned.
The Kaggle training notebook installs the **same versions** of pandas, scikit-learn, xgboost, shap, joblib and pyarrow, so the `.joblib` models load on the laptop without errors.

numpy is the one exception. Kaggle imports numpy before the first cell runs, and replacing a numpy that is already loaded breaks every later import.
So the notebook keeps Kaggle's numpy 2.x and tells pip not to change any library that is already loaded.
Model files written with numpy 2.x load with the laptop's newer numpy 2.4.6, and the notebook records the numpy it used in `models/metrics.json`.
If pip ever has to change a loaded library, the notebook stops with a clear "restart the session and Run All again" message instead of failing later.
