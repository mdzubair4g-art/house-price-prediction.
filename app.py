import streamlit as st
import pandas as pd
from house_price_utils import load_artifacts,train_and_save,FEATURES
st.set_page_config(page_title="Bengaluru House Price Predictor",page_icon="🏠",layout="wide")
st.markdown("""<style>.stApp{background:linear-gradient(135deg,#071426,#111e3a);color:#eef5ff}.block-container{max-width:1100px;padding-top:2rem}.hero{padding:1.4rem;border:1px solid #29476c;border-radius:20px;background:#102442}.stButton>button{background:#168bd2;color:white;border-radius:12px;font-weight:700;width:100%}</style>""",unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🏡 Bengaluru House Price Predictor</h1><p>Estimate a property price using a trained Linear Regression model and historical Bengaluru listings.</p></div>',unsafe_allow_html=True)
@st.cache_resource
def get_model():
 try: return load_artifacts()
 except FileNotFoundError:
  train_and_save(run_cv=False); return load_artifacts()
try: model,metrics,meta=get_model()
except Exception as e:
 st.error("Model setup failed. Check the dataset connection or train the model locally."); st.exception(e); st.stop()
a,b,c=st.columns(3)
a.metric("Test R²",f"{metrics['test_r2']:.3f}")
b.metric("Test MAE",f"₹{metrics['test_mae_lakhs']:.2f} lakh")
c.metric("Test RMSE",f"₹{metrics['test_rmse_lakhs']:.2f} lakh")
st.divider()
with st.form("predict"):
 st.subheader("Enter property details")
 loc=st.selectbox("Bengaluru locality",meta["locations"])
 x,y,z=st.columns(3)
 area=x.number_input("Built-up area (sq. ft.)",250,20000,1200,50)
 bhk=y.number_input("Bedrooms (BHK)",1,20,2)
 bath=z.number_input("Bathrooms",1,20,2)
 go=st.form_submit_button("Predict house price")
if go:
 if area/bhk<250: st.warning("Area per bedroom looks unusually low. Please verify.")
 else:
  value=float(model.predict(pd.DataFrame([{"location":loc,"total_sqft":area,"bhk":bhk,"bath":bath}],columns=FEATURES))[0])
  if value<=0: st.warning("The model returned a non-positive estimate. Try different inputs.")
  else:
   st.success("Estimated listing price")
   st.markdown(f"<h1 style='color:#69d8ff'>₹{value:,.2f} lakh</h1><h3>Approximately ₹{value/100:,.2f} crore</h3>",unsafe_allow_html=True)
   st.caption(f"{loc} · {bhk} BHK · {area:,.0f} sq. ft. · {bath} bathrooms")
with st.expander("About the model and its limitations"):
 st.write("Linear Regression with median imputation, scaling and one-hot encoded locality. Metrics above are measured on a held-out test set.")
 st.json(metrics)
 st.warning("Historical listings are not live transaction prices. This educational estimate is not a professional valuation or a guarantee.")
