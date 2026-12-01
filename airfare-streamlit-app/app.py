"""
Decoding Airfare: Streamlit fare predictor (MIS 545)

Loads the best model saved by the project notebook (best_model.joblib) and lets the
user change every input the model uses. Run locally with:  streamlit run app.py
"""
import datetime as dt
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# The best model: best_model.joblib saved by the notebook, kept next to this file
# ---------------------------------------------------------------------------
BEST_MODEL_PATH = Path(__file__).parent / "best_model.joblib"
TEST_MAE = 56.84            # test-set MAE ($) of the best model, from the notebook's results table
TRAIN_DAYS = (1, 60)        # days before departure covered by the data
DATA_MONTHS = range(4, 12)  # departure months in the data: April to November 2022
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

st.set_page_config(page_title="Airfare Predictor", page_icon="✈️", layout="wide")


@st.cache_resource
def load_best_model(path=BEST_MODEL_PATH):
    """Returns the saved dict: 'pipeline' (preprocessing + model), 'features', 'model_name', 'route_distance'."""
    return joblib.load(path)


@st.cache_resource
def load_explainer(_pipeline):
    model = _pipeline[-1]
    if not hasattr(model, "feature_importances_"):   # SHAP TreeExplainer needs a tree model (XGBoost / Random Forest)
        return None
    import shap
    return shap.TreeExplainer(model)


def categories(pipeline):
    """Options for each one-hot feature, read from the fitted encoder inside the pipeline."""
    ct = pipeline[0]
    cols = next(c for name, _, c in ct.transformers_ if name == "nom")
    encoder = ct.named_transformers_["nom"][-1]
    return {col: list(cats) for col, cats in zip(cols, encoder.categories_)}


def predict_fare(bundle, X):
    """The pipeline predicts log(fare); exp() turns it back into dollars."""
    return np.exp(bundle["pipeline"].predict(X[bundle["features"]]))


def original_names(ct):
    nom = next(c for name, _, c in ct.transformers_ if name == "nom")
    out = []
    for n in ct.get_feature_names_out():
        group, col = n.split("__", 1)
        out.append(next(c for c in nom if col.startswith(c + "_")) if group == "nom" else col)
    return out


def explain(bundle, explainer, X):
    """SHAP value per original feature (log-fare units) and the base value."""
    ct, model = bundle["pipeline"][0], bundle["pipeline"][-1]
    Xt = ct.transform(X[bundle["features"]])
    Xt = (Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)).astype(float)
    if type(model).__name__ == "XGBRegressor":
        Xt[Xt == 0] = np.nan          # XGBoost was trained on a sparse matrix, where zeros are "missing"
    sv = np.asarray(explainer.shap_values(Xt))[0]
    contrib = pd.Series(sv, index=original_names(ct)).groupby(level=0).sum()
    return contrib, float(np.ravel(explainer.expected_value)[0])


# ---------------------------------------------------------------------------
# Load the model
# ---------------------------------------------------------------------------
if not BEST_MODEL_PATH.exists():
    st.error(f"Model file not found: {BEST_MODEL_PATH.name}. Download best_model.joblib from "
             "Google Drive (MIS545_airfare folder) and put it next to app.py.")
    st.stop()

try:
    best_model = load_best_model()
except Exception as e:
    import sys
    import sklearn
    import xgboost
    st.error("Could not load best_model.joblib. This almost always means the package versions here differ from "
             "the Colab runtime that saved the model (Python 3.13, scikit-learn 1.6.1, xgboost 3.4.1).\n\n"
             f"This server has Python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, "
             f"xgboost {xgboost.__version__}.\n\nError: {type(e).__name__}: {e}")
    st.stop()
pipeline = best_model["pipeline"]
cats = categories(pipeline)
route_distance = best_model.get("route_distance", {})

st.title("✈️ Decoding Airfare: Fare Predictor")
st.caption("Predicts a one-way economy fare. The model was trained on Expedia searches from 2022, "
           "so prices are at 2022 levels.")

with st.sidebar:
    st.header("Model")
    st.write(f"**{best_model['model_name']}**")
    st.write(f"Test MAE: ${TEST_MAE:.2f}")
    st.caption(f"Loaded from {BEST_MODEL_PATH.name}")
    st.divider()
    mode = st.radio("How do you want to enter the timing?",
                    ["Pick dates", "Set each value myself"],
                    help="'Pick dates' works out days before departure, weekdays and month from two dates. "
                         "'Set each value myself' lets you change each of them directly.")

# ---------------------------------------------------------------------------
# Inputs: every feature the model uses can be changed
# ---------------------------------------------------------------------------
st.subheader("Flight")
routes = cats["route"]
origins = sorted({r.split("-")[0] for r in routes})
c1, c2, c3 = st.columns(3)
origin = c1.selectbox("From (airport)", origins)
destinations = sorted(r.split("-")[1] for r in routes if r.startswith(origin + "-"))
destination = c2.selectbox("To (airport)", destinations)
route = f"{origin}-{destination}"
airline = c3.selectbox("Airline", sorted(cats["airline"]))

c4, c5, c6 = st.columns(3)
num_stops = c4.selectbox("Stops", [0, 1, 2, 3],
                         format_func=lambda s: "Nonstop" if s == 0 else f"{s} stop{'s' if s > 1 else ''}")
default_distance = int(route_distance.get(route, 1000))
distance = c5.number_input("Distance (miles)", min_value=50, max_value=6000, value=default_distance, step=10,
                           help="Defaults to the typical distance for this route")
estimate = int(round((default_distance * 0.13 + 45 + 100 * num_stops) / 5) * 5)
duration_min = c6.number_input("Total travel time (minutes)", min_value=30, max_value=3000, value=estimate, step=5,
                               help="Starts at a rough estimate from distance and stops; change it to the real time")

c7, c8 = st.columns(2)
basic_economy = c7.toggle("Basic economy fare")
multi_airline = c8.toggle("Itinerary uses more than one airline")

st.subheader("Timing")
if mode == "Pick dates":
    t1, t2 = st.columns(2)
    today = dt.date.today()
    search_date = t1.date_input("Search (booking) date", today)
    flight_date = t2.date_input("Flight date", today + dt.timedelta(days=28))
    days_before = (flight_date - search_date).days
    if days_before < 1:
        st.error("The flight date must be at least one day after the search date.")
        st.stop()
    search_weekday = search_date.strftime("%A")
    departure_weekday = flight_date.strftime("%A")
    departure_month = flight_date.month
    st.caption(f"Days before departure: **{days_before}** · search weekday: **{search_weekday}** · "
               f"departure weekday: **{departure_weekday}** · departure month: **{MONTHS[departure_month - 1]}**")
else:
    t1, t2, t3, t4 = st.columns(4)
    days_before = t1.slider("Days before departure", 1, 90, 28)
    search_weekday = t2.selectbox("Search weekday", WEEKDAYS)
    departure_weekday = t3.selectbox("Departure weekday", WEEKDAYS, index=4)
    departure_month = t4.selectbox("Departure month", list(range(1, 13)), index=8,
                                   format_func=lambda m: MONTHS[m - 1])
    flight_date = None

if days_before > TRAIN_DAYS[1]:
    st.warning(f"The data only covers searches {TRAIN_DAYS[0]}–{TRAIN_DAYS[1]} days before departure, "
               "so treat this prediction with caution.")
if departure_month not in DATA_MONTHS:
    st.warning(f"{MONTHS[departure_month - 1]} departures were not in the data, so treat this prediction with caution.")

X = pd.DataFrame([{
    "airline": airline,
    "route": route,
    "search_weekday": search_weekday,
    "departure_weekday": departure_weekday,
    "num_stops": num_stops,
    "days_before_departure": days_before,
    "distance": float(distance),
    "duration_min": float(duration_min),
    "isBasicEconomy": int(basic_economy),
    "multi_airline": int(multi_airline),
    "departure_month": departure_month,
}])

# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
fare = float(predict_fare(best_model, X)[0])
st.divider()
m1, m2, m3 = st.columns(3)
m1.metric("Predicted fare", f"${fare:,.2f}")
m2.metric("Likely range (± test MAE)", f"${max(fare - TEST_MAE, 0):,.0f} – ${fare + TEST_MAE:,.0f}")
m3.metric("Days before departure", days_before)

with st.expander("Model inputs used for this prediction"):
    st.dataframe(X.T.rename(columns={0: "value"}), use_container_width=True)

tab1, tab2 = st.tabs(["When to book", "Why this price? (SHAP)"])

# ---- When to book: same flight, searched 1..60 days ahead ----
with tab1:
    days = np.arange(TRAIN_DAYS[0], TRAIN_DAYS[1] + 1)
    curve_X = pd.concat([X] * len(days), ignore_index=True)
    curve_X["days_before_departure"] = days
    if flight_date is not None:   # the search weekday moves with the search date
        curve_X["search_weekday"] = [(flight_date - dt.timedelta(days=int(d))).strftime("%A") for d in days]
    curve = pd.Series(predict_fare(best_model, curve_X), index=days)
    best_day = int(curve.idxmin())

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(curve.index, curve.values, "b-", label="Predicted fare")
    ax.scatter([best_day], [curve[best_day]], color="green", s=60, zorder=3, label=f"Cheapest: {best_day} days out")
    if days_before in curve.index:
        ax.scatter([days_before], [fare], color="red", s=60, zorder=3, label=f"Your choice: {days_before} days out")
    ax.invert_xaxis()
    ax.set(xlabel="Days before departure", ylabel="Predicted fare ($)")
    ax.grid(alpha=0.3)
    ax.legend()
    st.pyplot(fig)

    msg = f"Cheapest predicted time to book: **{best_day} days before departure** at **${curve[best_day]:,.2f}**"
    if flight_date is not None:
        msg += f" (search on {flight_date - dt.timedelta(days=best_day):%a %b %d, %Y})"
    if days_before in curve.index and curve[best_day] < fare:
        msg += f", ${fare - curve[best_day]:,.2f} less than your choice."
    st.write(msg)

# ---- SHAP: how each input moves this prediction ----
with tab2:
    explainer = load_explainer(pipeline)
    if explainer is None:
        st.info("SHAP explanations are available for tree models (XGBoost / Random Forest).")
    else:
        contrib, base = explain(best_model, explainer, X)
        pct = ((np.exp(contrib) - 1) * 100).sort_values()
        labels = [f"{f} = {X[f].iloc[0]}" for f in pct.index]
        fig2, ax2 = plt.subplots(figsize=(10, 4.5))
        ax2.barh(labels, pct.values, color=["#2e7d32" if v < 0 else "#c62828" for v in pct.values])
        ax2.axvline(0, color="black", lw=0.8)
        ax2.set(xlabel="Effect on predicted fare (%)")
        ax2.grid(axis="x", alpha=0.3)
        st.pyplot(fig2)
        st.caption(f"The model starts from a typical fare of ${np.exp(base):,.2f}. Red bars push the fare up and "
                   f"green bars push it down; together they give the prediction of ${fare:,.2f}.")
