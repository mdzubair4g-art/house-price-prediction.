"""Data preparation and Linear Regression training for Bengaluru house prices."""
from pathlib import Path
import json, re, urllib.request
import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"/"Bengaluru_House_Data.csv"
ART=ROOT/"artifacts"
MODEL=ART/"linear_regression_pipeline.joblib"
METRICS=ART/"metrics.json"
META=ART/"model_metadata.json"
FEATURES=["location","total_sqft","bhk","bath"]
NUM=["total_sqft","bhk","bath"]
URL="https://raw.githubusercontent.com/Lokeshrathi/Bangalore-House-Prices/master/Bengaluru_House_Data.csv"

def parse_total_sqft(v):
    if pd.isna(v): return np.nan
    s=str(v).strip().lower().replace(",","")
    nums=re.findall(r"\d+(?:\.\d+)?",s)
    if not nums: return np.nan
    x=float(np.mean([float(n) for n in nums[:2]])) if len(nums)>1 and "-" in s else float(nums[0])
    for unit,factor in {"sq. meter":10.7639,"sq meter":10.7639,"sqm":10.7639,"sq. yards":9,"sq yards":9,"sq yd":9,"perch":272.25,"ground":2400,"cents":435.6,"guntha":1089,"acre":43560,"acres":43560}.items():
        if unit in s: return x*factor
    return x

def parse_bhk(v):
    if pd.isna(v): return np.nan
    m=re.search(r"\d+(?:\.\d+)?",str(v))
    return float(m.group()) if m else np.nan

def load_data(path=None):
    p=Path(path) if path else DATA
    if not p.exists():
        p.parent.mkdir(parents=True,exist_ok=True)
        req=urllib.request.Request(URL,headers={"User-Agent":"StudentHousePriceProject/1.0"})
        with urllib.request.urlopen(req,timeout=45) as r: content=r.read()
        if len(content)<1000 or b"location" not in content[:1000].lower(): raise RuntimeError("Dataset download failed; place Bengaluru_House_Data.csv in data/.")
        p.write_bytes(content)
    df=pd.read_csv(p); df.columns=df.columns.str.strip().str.lower()
    return df

def clean_data(raw):
    df=raw.copy(); df.columns=df.columns.str.strip().str.lower()
    required={"location","size","total_sqft","bath","price"}
    if required-set(df.columns): raise ValueError(f"Missing columns: {sorted(required-set(df.columns))}")
    df=df.drop_duplicates()
    df["location"]=df.location.astype("string").str.strip().str.replace(r"\s+"," ",regex=True)
    df["bhk"]=df["size"].apply(parse_bhk); df["total_sqft"]=df.total_sqft.apply(parse_total_sqft)
    for c in ["bath","price"]: df[c]=pd.to_numeric(df[c],errors="coerce")
    df=df.dropna(subset=["location","bhk","total_sqft","bath","price"])
    df=df.replace([np.inf,-np.inf],np.nan).dropna(subset=FEATURES+["price"])
    df=df[df.bhk.between(1,20)&df.total_sqft.between(250,20000)&df.bath.between(1,20)&df.price.between(1,10000)]
    df=df[(df.total_sqft/df.bhk>=250)&(df.bath<=df.bhk+2)].copy()
    if len(df)>=100:
        pps=df.price*100000/df.total_sqft; lo,hi=pps.quantile([.005,.995]); df=df[pps.between(lo,hi)].copy()
    df["location"]=df.location.astype(str)
    return df[FEATURES+["price"]].reset_index(drop=True)

def build_pipeline():
    numeric=Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())])
    category=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore",min_frequency=8))])
    prep=ColumnTransformer([("numeric",numeric,NUM),("location",category,["location"])])
    return Pipeline([("preprocess",prep),("regression",LinearRegression())])

def train_and_save(data_path=None,run_cv=True):
    raw=load_data(data_path); df=clean_data(raw)
    if len(df)<50: raise ValueError(f"Only {len(df)} clean rows; at least 50 required.")
    X=df[FEATURES]; y=df.price
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
    model=build_pipeline(); model.fit(Xtr,ytr); pred=model.predict(Xte)
    metrics={"model":"Linear Regression","raw_rows":len(raw),"clean_rows":len(df),"train_rows":len(Xtr),"test_rows":len(Xte),"test_r2":float(r2_score(yte,pred)),"test_mae_lakhs":float(mean_absolute_error(yte,pred)),"test_rmse_lakhs":float(np.sqrt(mean_squared_error(yte,pred)))}
    if run_cv:
        scores=cross_val_score(model,Xtr,ytr,cv=KFold(5,shuffle=True,random_state=42),scoring="r2")
        metrics.update(cv_r2_mean=float(scores.mean()),cv_r2_std=float(scores.std()))
    ART.mkdir(exist_ok=True)
    dump(model,MODEL); METRICS.write_text(json.dumps(metrics,indent=2))
    META.write_text(json.dumps({"locations":sorted(df.location.unique().tolist()),"features":FEATURES,"price_unit":"INR lakhs"},indent=2))
    return metrics

def load_artifacts():
    if not all(p.exists() for p in [MODEL,METRICS,META]): raise FileNotFoundError("Run python train_model.py first.")
    return load(MODEL),json.loads(METRICS.read_text()),json.loads(META.read_text())
