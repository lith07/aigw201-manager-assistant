# Retail Manager AI Assistant (AIGW201 Coursework)

An MVP chatbot that helps a retail manager. It can:

1. **Chat in English** and remember the conversation (follow-up questions work).
2. **Analyse sales data** (e.g. "What were total sales last month?", "Top 5 countries by revenue?").
3. **Run ML models** (customer segments, churn prediction, next-month revenue forecast).

The LLM decides by itself when to call a Python tool (**function calling**), runs it, and explains the result.

> Status: Step 2 of 10 (EDA notebook). Sections marked _TODO_ are filled in by later steps.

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
│   ├── tools/             # functions the LLM can call (Step 5)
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
| `02_train_models.ipynb` | _TODO (Step 4)_ | |
| `03_ollama_server.ipynb` | _TODO (Step 6)_ | GPU; internet on |

To run a notebook: on Kaggle choose **Create > New Notebook**, then **File > Import Notebook** and upload the `.ipynb` file. Add the dataset with **Add Input**, then **Run All**. Outputs (figures, JSON) appear under `/kaggle/working`, where you can download them.

## 6. Running the system

_TODO (Steps 6 and 8):_
1. Start the Ollama + ngrok notebook on Kaggle and copy its public URL.
2. Put that URL in `.env` as `OLLAMA_BASE_URL`.
3. Run `streamlit run app.py`.

## 7. Data pipeline

_TODO (Step 3):_ ingestion, cleaning (cancellations, missing Customer ID, outliers), feature engineering (RFM, churn label), scaling.

## 8. ML models and results

_TODO (Step 4):_

| Task | Models | Metric(s) |
|---|---|---|
| Customer segmentation | RFM + KMeans | silhouette score |
| Churn classification | Logistic Regression vs Random Forest vs XGBoost (GridSearchCV) | F1, ROC-AUC, confusion matrix, SHAP |
| Next-month revenue forecast (stretch) | _TBD_ | MAE, RMSE |

Trained model download link: _TODO_

## 9. Function calling (tools)

_TODO (Steps 5 and 7):_ list of tools, their descriptions, and an example tool-call trace.

## 10. Tests and demo

_TODO (Step 9):_ `pytest` results and demo GIF.

## 11. Notes on version matching

The ML libraries in `requirements.txt` (pandas, numpy, scikit-learn, xgboost, joblib) are pinned.
The Kaggle training notebook installs the **same versions**, so the `.joblib` models load on the laptop without errors.
