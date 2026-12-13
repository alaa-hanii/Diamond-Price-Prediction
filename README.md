# 💎 Diamond Price Prediction

A Machine Learning project that predicts diamond prices from their physical
and quality attributes, comparing four regression models, with an
interactive Streamlit web app to try the models live.

**🚀 Live demo:** https://diamond-price-prediction-jzg4fbfcabrmiajle9mkn7.streamlit.app/

<img width="1364" height="639" alt="image" src="https://github.com/user-attachments/assets/a9abbb11-7cce-472c-95a1-3f9676a88362" />


## Overview

Diamond prices depend on weight, cut quality, color, clarity, and
dimensions. This project trains and compares four regression models on the
classic Diamonds dataset (53,940 diamonds) to find which one predicts
prices most accurately, then serves the trained models through a simple
web interface where anyone can enter a diamond's details and get a price
estimate from each model.

## Dataset

- **Source:** [Diamonds dataset on Kaggle](https://www.kaggle.com/datasets/shivam2503/diamonds)
- **Size:** 53,940 rows, 10 attributes
- **Target:** `price` (USD)
- **Features:** `carat`, `cut`, `color`, `clarity`, `depth`, `table`,
  `x`, `y`, `z`

## Approach

1. **EDA** — distributions, the strong carat–price relationship
   (correlation ≈ 0.92), and a correlation heatmap.
2. **Cleaning** — removed duplicate rows, rows with zero dimensions, and
   extreme dimension outliers (`y`/`z` ≥ 30), leaving 53,772 rows.
3. **Split** — 80/20 train/test split with `random_state=42`, shared by
   every model so the comparison is fair.
4. **Encoding & scaling** — each model uses the preprocessing that suits
   it: one-hot encoding + scaling for Linear Regression, ordinal encoding
   (with the correct quality order) + scaling for KNN, and ordinal
   encoding without scaling for the tree-based models.
5. **Evaluation** — MSE and RMSE on the same held-out test set, with
   hyperparameters tuned per model (k for KNN, `max_depth` for the
   Decision Tree with cross-validation, `n_estimators` for Random Forest).

## Results

| Model | Best setting | Test RMSE (USD) |
|---|---|---:|
| **Random Forest** | 200 trees | **522.99** |
| Decision Tree | max_depth = 11 | 612.09 |
| KNN | k = 7, ordinal encoding | 702.45 |
| Linear Regression | log(price) target | 782.81 |
| KNN | k = 5, one-hot encoding | 826.29 |

**Key findings**

- Random Forest was the most accurate model, about $89 better than the
  best single Decision Tree and about $180 better than the best KNN.
- Encoding matters: switching KNN from one-hot to ordinal encoding with
  the correct quality order (Fair → Ideal, J → D, I1 → IF) reduced its
  RMSE from $826.29 to $702.45, because one-hot encoding discards the
  quality ranking that distance-based models rely on.
- Carat was by far the most important feature, followed by the diamond's
  dimensions and clarity.
- An unlimited Decision Tree overfit badly (train RMSE ≈ $7 vs. test
  RMSE ≈ $728); limiting `max_depth` to 11 fixed most of that.

## Web App

The Streamlit app lets you pick a model, adjust the diamond's attributes
with sliders and dropdowns, and instantly see the predicted price,
optionally comparing all four models side by side. Models are trained
once on the project's training split and cached, so predictions are
instant after the first load.

## Run Locally

```bash
git clone <this-repository-url>
cd <repository-folder>
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```text
.
├── app.py                  # Streamlit web app
├── diamonds.csv            # Dataset
├── requirements.txt        # Python dependencies
├── assets/
│   └── model-comparison.png
└── README.md
```

The full analysis notebook (EDA, preprocessing, model training, tuning,
and final comparison) was developed as part of the course project.

## Tech Stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Streamlit

## Team

Machine Learning course project — Faculty of Computers and Information,
Tanta University.

<!-- Add team member names here -->

## Limitations & Future Work

- Predictions are estimates; even the best model has an RMSE of about
  $523, and errors grow for very expensive diamonds.
- Hyperparameter search was intentionally kept simple and course-level;
  wider tuning (e.g. Random Forest depth, KNN distance weighting) and
  gradient boosting could improve accuracy further.
- The app retrains the models on startup and caches them; a production
  version would load pre-trained model files instead.
