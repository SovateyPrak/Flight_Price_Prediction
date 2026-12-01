# Decoding Airfare: Fare Predictor (Streamlit)

MIS 545 project app. It loads the best model from the project notebook (`best_model.joblib`, currently XGBoost) and predicts a one-way fare. The user can change every input the model uses:

- Flight: origin, destination, airline, stops, distance, travel time, basic economy, multi-airline
- Timing: pick a search date and a flight date, or set days before departure, search weekday, departure weekday and departure month yourself

It also shows a "when to book" curve (the same flight searched 1–60 days ahead) and a SHAP chart explaining the prediction.

## Folder contents

```
app.py             the Streamlit app
best_model.joblib  the best model (you add this, see step 1)
requirements.txt   Python packages
README.md
```

## 1. Add the model file

In Google Drive, open `MyDrive/MIS545_airfare/`, download `best_model.joblib`, and put it in this folder next to `app.py`.

## 2. Package versions (already set)

The model was saved in Colab, and a saved scikit-learn/XGBoost model loads only with the same versions. `requirements.txt` is already pinned to the Colab runtime that saved it: **Python 3.13**, scikit-learn 1.6.1, xgboost 3.4.1, numpy 2.4.6, pandas 2.2.3. If you retrain later in an updated Colab, re-check the versions with this cell and update `requirements.txt`:

```python
import sklearn, xgboost, pandas, numpy, matplotlib, shap, joblib, streamlit, sys
print(f"""streamlit
scikit-learn=={sklearn.__version__}
xgboost=={xgboost.__version__}
pandas=={pandas.__version__}
numpy=={numpy.__version__}
matplotlib=={matplotlib.__version__}
shap=={shap.__version__}
joblib=={joblib.__version__}""")
print("Python", sys.version.split()[0])
```

(If `streamlit` isn't installed in Colab, run `%pip install -q streamlit` first, or remove it from the import line; it stays unpinned.) Note the Python version it prints for step 4.

## 3. Push to GitHub

Create an empty repository on github.com (for example `airfare-streamlit-app`), then in this folder:

```
git init
git add .
git commit -m "Airfare fare predictor Streamlit app"
git branch -M main
git remote add origin https://github.com/<your-username>/airfare-streamlit-app.git
git push -u origin main
```

GitHub accepts files up to 100 MB, so `best_model.joblib` can be committed normally.

## 4. Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Choose your repository, branch `main`, and main file `app.py`.
4. Under **Advanced settings**, set the Python version to **3.13** (the default, 3.14, cannot load the model). To change the version of an app that is already deployed, delete the app and deploy it again.
5. Click **Deploy**. You get a public `https://<name>.streamlit.app` link.

Every `git push` to `main` updates the app automatically.

## Run it on your own computer (optional)

```
pip install -r requirements.txt
streamlit run app.py
```

## Notes

- The model predicts log(fare); the app converts it back to dollars.
- Prices are at 2022 levels (the data is Expedia searches from April–October 2022).
- Typical error: ± $56.84 (test MAE).
- If you retrain and a different model wins, replace `best_model.joblib` and update `TEST_MAE` at the top of `app.py`.
