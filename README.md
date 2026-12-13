# Diamond Price Prediction — Streamlit App

Interactive UI for the Machine Learning course project: choose a model
(Random Forest, Decision Tree, KNN, or Linear Regression), enter the
diamond details, and predict its price.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy for free (get a public link)

1. Create a new GitHub repository and upload these files:
   `app.py`, `requirements.txt`, `diamonds.csv`, `README.md`.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, choose the repository, branch `main`,
   and main file path `app.py`, then click **Deploy**.
4. Streamlit gives you a public link like
   `https://your-app-name.streamlit.app` — that is the link to share.

The first load trains the models once (about a minute); after that they
are cached and predictions are instant.
