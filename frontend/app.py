"""Demo page for the sales prediction API."""

import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:7860").rstrip("/")
STORES = {
    "OUT001": "Large supermarket, tier 2 city, opened 1987",
    "OUT002": "Small food mart, tier 3 city, opened 1998",
    "OUT003": "Medium department store, tier 1 city, opened 1999",
    "OUT004": "Medium supermarket, tier 2 city, opened 2009",
}

st.set_page_config(page_title="SuperKart sales forecast", layout="centered")
st.title("How much will this product sell?")
st.write("Describe a product and choose a store. The model estimates the product's total sales there.")
st.caption("Coursework demo on a sample dataset.")

try:
    options = requests.get(f"{API_URL}/options", timeout=30).json()
except requests.RequestException:
    st.error("The prediction service isn't answering. Please try again in a minute.")
    st.stop()

with st.form("product"):
    row = {
        "Store_Id": st.selectbox("Store", options["Store_Id"], format_func=lambda key: f"{key}: {STORES.get(key, '')}"),
        "Product_Type": st.selectbox("Product type", options["Product_Type"]),
        "Product_Sugar_Content": st.selectbox("Sugar content", options["Product_Sugar_Content"]),
        "Product_MRP": st.number_input("Price", min_value=0.0, value=147.0, step=1.0),
        "Product_Weight": st.number_input("Weight", min_value=0.0, value=12.7, step=0.1),
        "Product_Allocated_Area": st.number_input("Share of the store's display area", 0.0, 1.0, 0.06, 0.01),
    }
    submitted = st.form_submit_button("Estimate sales", type="primary")

if submitted:
    try:
        answer = requests.post(f"{API_URL}/predict", json=row, timeout=30)
        body = answer.json()
    except requests.RequestException:
        st.error("The prediction service isn't answering. Please try again in a minute.")
        st.stop()
    if answer.ok:
        st.metric("Estimated total sales", f"{body['predicted_sales']:,.0f}")
    else:
        st.error("\n\n".join(body["errors"]))
