import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

st.set_page_config(page_title="Diamond Price Prediction", page_icon="💎")

CAT_COLS = ["cut", "color", "clarity"]
ORDINAL_CATEGORIES = [
    ["Fair", "Good", "Very Good", "Premium", "Ideal"],
    ["J", "I", "H", "G", "F", "E", "D"],
    ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"],
]
MODEL_RMSE = {
    "Random Forest": 522.99,
    "Decision Tree": 612.09,
    "KNN": 702.45,
    "Linear Regression": 782.81,
}


@st.cache_resource(show_spinner="Training the models, please wait...")
def train_models():
    df = pd.read_csv("diamonds.csv")
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    df = df.drop_duplicates()
    df = df[(df["x"] > 0) & (df["y"] > 0) & (df["z"] > 0)]
    df = df[(df["y"] < 30) & (df["z"] < 30)]

    X = df.drop(columns=["price"])
    y = df["price"]
    # Same split as the project notebook: the app reuses the exact models
    # the team trained and evaluated, it does not train on all the data.
    X, _, y, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    num_cols = [c for c in X.columns if c not in CAT_COLS]

    onehot_pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="first"), CAT_COLS),
    ])
    ordinal_scaled_pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", Pipeline([
            ("ord", OrdinalEncoder(categories=ORDINAL_CATEGORIES)),
            ("sc", StandardScaler()),
        ]), CAT_COLS),
    ])
    ordinal_pre = ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OrdinalEncoder(categories=ORDINAL_CATEGORIES), CAT_COLS),
    ])

    models = {
        "Random Forest": Pipeline([
            ("pre", ordinal_pre),
            ("model", RandomForestRegressor(
                n_estimators=200, random_state=42, n_jobs=-1)),
        ]),
        "Decision Tree": Pipeline([
            ("pre", ordinal_pre),
            ("model", DecisionTreeRegressor(max_depth=11, random_state=42)),
        ]),
        "KNN": Pipeline([
            ("pre", ordinal_scaled_pre),
            ("model", KNeighborsRegressor(n_neighbors=7)),
        ]),
        "Linear Regression": Pipeline([
            ("pre", onehot_pre),
            ("model", LinearRegression()),
        ]),
    }

    for name, pipe in models.items():
        # Linear Regression was trained on log(price) in the project
        target = np.log(y) if name == "Linear Regression" else y
        pipe.fit(X, target)
    return models


def predict(models, name, sample):
    price = models[name].predict(sample)[0]
    if name == "Linear Regression":
        price = np.exp(price)
    return float(price)


st.title("💎 Diamond Price Prediction")
st.write(
    "Choose a model, enter the diamond details, and predict its price. "
    "This app is part of a Machine Learning course project comparing "
    "Linear Regression, KNN, Decision Tree, and Random Forest."
)

models = train_models()

with st.sidebar:
    st.header("Diamond details")
    model_name = st.selectbox("Model", list(models.keys()))
    carat = st.slider("Carat", 0.20, 5.01, 0.70, 0.01)
    cut = st.selectbox("Cut", ORDINAL_CATEGORIES[0], index=4)
    color = st.selectbox("Color (D is best)", list(reversed(ORDINAL_CATEGORIES[1])), index=1)
    clarity = st.selectbox("Clarity", ORDINAL_CATEGORIES[2], index=4)
    depth = st.slider("Depth %", 43.0, 79.0, 61.8, 0.1)
    table = st.slider("Table %", 43.0, 95.0, 57.0, 1.0)
    x = st.slider("Length x (mm)", 3.0, 10.7, 5.7, 0.1)
    y_dim = st.slider("Width y (mm)", 3.0, 10.7, 5.7, 0.1)
    z = st.slider("Depth z (mm)", 1.0, 6.9, 3.5, 0.1)
    compare = st.checkbox("Compare all models", value=True)

sample = pd.DataFrame([{
    "carat": carat, "cut": cut, "color": color, "clarity": clarity,
    "depth": depth, "table": table, "x": x, "y": y_dim, "z": z,
}])

if st.button("Predict Price", type="primary"):
    price = predict(models, model_name, sample)
    st.metric(f"Predicted price ({model_name})", f"${price:,.2f}")
    st.caption(
        f"This model's RMSE on the project test set was "
        f"${MODEL_RMSE[model_name]:,.2f}, so treat the prediction as an estimate."
    )

    if compare:
        rows = [
            {
                "Model": name,
                "Predicted price ($)": round(predict(models, name, sample), 2),
                "Test RMSE ($)": MODEL_RMSE[name],
            }
            for name in models
        ]
        st.subheader("All models on this diamond")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

st.divider()
st.caption(
    "Models are trained once and cached. Random Forest was the best model "
    "in the project (RMSE $522.99), followed by Decision Tree ($612.09), "
    "KNN with ordinal encoding ($702.45), and Linear Regression ($782.81)."
)
