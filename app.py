
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

st.title("Used Car Price Prediction")

df = pd.read_csv("car_prediction_data.csv")

X = df.drop(columns=["Selling_Price"])
y = df["Selling_Price"]

num_cols = X.select_dtypes(exclude="object").columns.tolist()
cat_cols = X.select_dtypes(include="object").columns.tolist()

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

model = RandomForestRegressor(n_estimators=200, random_state=42)
pipe = Pipeline([("pre", pre), ("model", model)])
pipe.fit(X, y)

st.sidebar.header("Enter Car Details")

car_name = st.sidebar.selectbox("Car Name", sorted(df["Car_Name"].unique()))
year = st.sidebar.slider("Year", int(df["Year"].min()), int(df["Year"].max()), 2015)
present_price = st.sidebar.number_input("Present Price", value=float(df["Present_Price"].median()))
kms = st.sidebar.number_input("Kms Driven", value=int(df["Kms_Driven"].median()))
fuel = st.sidebar.selectbox("Fuel Type", sorted(df["Fuel_Type"].unique()))
seller = st.sidebar.selectbox("Seller Type", sorted(df["Seller_Type"].unique()))
trans = st.sidebar.selectbox("Transmission", sorted(df["Transmission"].unique()))
owner = st.sidebar.number_input("Owner", value=0)

sample = pd.DataFrame([{
    "Car_Name": car_name,
    "Year": year,
    "Present_Price": present_price,
    "Kms_Driven": kms,
    "Fuel_Type": fuel,
    "Seller_Type": seller,
    "Transmission": trans,
    "Owner": owner
}])

pred = pipe.predict(sample)[0]
st.metric("Predicted Selling Price (Lakhs)", round(pred, 2))

rf = pipe.named_steps["model"]
feature_names = pipe.named_steps["pre"].get_feature_names_out()
imp = pd.DataFrame({"Feature": feature_names, "Importance": rf.feature_importances_})\
        .sort_values("Importance", ascending=False).head(10)

st.subheader("Top Feature Importance")
st.bar_chart(imp.set_index("Feature"))

st.subheader("Dataset Price Distribution")
st.line_chart(df["Selling_Price"])
