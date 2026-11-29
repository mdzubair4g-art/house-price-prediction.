# Bengaluru House Price Prediction System

End-to-end internship project using Python, Pandas, NumPy, Scikit-learn, Linear Regression and Streamlit.

## What it does
- Cleans missing, duplicate and malformed records.
- Parses square-foot ranges and common area units; extracts BHK counts.
- Explores housing data in the included Google Colab notebook.
- Trains a preprocessing + Linear Regression pipeline with a reproducible 80/20 split.
- Reports held-out R², MAE and RMSE; optionally runs 5-fold cross-validation.
- Saves and reloads the model with Joblib.
- Provides a Streamlit interface for Bengaluru locality, area, BHK and bathroom inputs.

## Dataset
Configured for the Bengaluru House Data CSV with columns such as location, size, total_sqft, bath and price. Public mirror: https://github.com/Lokeshrathi/Bangalore-House-Prices . Dataset is historical listing data, not live transactions. Check source licensing before redistribution. CSV is downloaded on first training run and is not committed.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```
Model artifacts and measured metrics are written to `artifacts/`. Never report an accuracy number before running training.

## Google Colab
Open `notebooks/House_Price_Prediction.ipynb` in Colab and run cells from top to bottom. The notebook downloads data, explores, cleans, trains and evaluates.

## Live deployment
**Streamlit app:** https://mdzubair4g-art-house-price-prediction--app-n7z2uq.streamlit.app/

The app is deployed on Streamlit Community Cloud from this repository (`main` branch, `app.py`). The owner has confirmed that the app opens and returns a prediction from the interface.

To manage or redeploy it, visit https://share.streamlit.io/. The first startup requires network access to the dataset mirror so the model can train. Hosting is separate from GitHub Pages.

## Limitations
The model omits property age, floor, amenities, building quality, legal status and current market conditions. Test R² is not a guarantee of an individual prediction. Use only as an educational estimate, not as the sole basis for a purchase or loan.

## Internship checklist
- [ ] Run notebook in Colab.
- [ ] Train locally and inspect measured test metrics.
- [x] Open the deployed Streamlit app and confirm a prediction is returned (owner-tested).
- [x] Deploy the Streamlit app and add the live URL.
- [ ] Submit GitHub and LinkedIn links.
