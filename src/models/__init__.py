"""ML models trained in notebooks/02_train_models.ipynb and used by the chatbot's tools.

segmentation.py  RFM + KMeans customer segments, with business names
churn.py         churn classifier: Logistic Regression vs Random Forest vs XGBoost
forecast.py      daily Poisson regression -> monthly revenue forecast (stretch goal)
store.py         save / load the .joblib files in models/
"""
