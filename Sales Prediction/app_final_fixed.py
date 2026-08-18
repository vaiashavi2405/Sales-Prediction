
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Outlet Sales AI",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

AUTHOR_NAME = "Vaishnavi Dawkhar"
MODEL_FILE = "knn_model.pkl"
FEATURE_FILE = "features.pkl"
HISTORY_FILE = "prediction_history.csv"

# ============================================================
# DESIGN
# ============================================================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #100c2b 0%, #17134b 45%, #0b1f3a 100%);
    color: white;
}

#MainMenu, footer, header {
    visibility: hidden;
}

.block-container {
    max-width: 1350px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero-card {
    padding: 42px 48px;
    border-radius: 28px;
    background: linear-gradient(135deg, #5b21b6, #3730a3, #1d4ed8);
    box-shadow: 0 20px 55px rgba(0,0,0,.35);
    margin-bottom: 28px;
    border: 1px solid rgba(255,255,255,.15);
}

.hero-title {
    font-size: 44px;
    font-weight: 800;
    margin: 0;
}

.hero-subtitle {
    font-size: 18px;
    color: #e0e7ff;
    margin-top: 8px;
}

.card {
    background: rgba(255,255,255,.08);
    border: 1px solid rgba(255,255,255,.12);
    border-radius: 20px;
    padding: 20px;
    box-shadow: 0 10px 30px rgba(0,0,0,.20);
}

.section-title {
    font-size: 25px;
    font-weight: 750;
    margin: 22px 0 12px;
}

.result-card {
    padding: 32px;
    border-radius: 24px;
    text-align: center;
    background: linear-gradient(135deg, rgba(16,185,129,.22), rgba(59,130,246,.20));
    border: 2px solid rgba(52,211,153,.45);
    margin-top: 25px;
}

.result-label {
    font-size: 18px;
    color: #cbd5e1;
}

.result-value {
    font-size: 44px;
    font-weight: 800;
    color: #6ee7b7;
}

.author {
    text-align: center;
    color: #c4b5fd;
    font-weight: 700;
    margin-top: 30px;
}

div.stButton > button {
    border-radius: 14px;
    min-height: 3.2rem;
    font-weight: 800;
    font-size: 17px;
    background: linear-gradient(90deg, #7c3aed, #2563eb);
    color: white;
    border: none;
}

div.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 28px rgba(59,130,246,.35);
}

div[data-testid="stMetric"] {
    background: rgba(255,255,255,.08);
    border: 1px solid rgba(255,255,255,.12);
    border-radius: 18px;
    padding: 15px;
}

div[data-testid="stMetricValue"] {
    color: white;
}

div[data-baseweb="select"] > div,
.stNumberInput input {
    border-radius: 12px !important;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD MODEL
# ============================================================
@st.cache_resource
def load_model():
    with open(MODEL_FILE, "rb") as f:
        model = pickle.load(f)

    with open(FEATURE_FILE, "rb") as f:
        features = pickle.load(f)

    return model, features

try:
    model, features = load_model()
except Exception as e:
    st.error("Model files could not be loaded.")
    st.warning(
        "Keep knn_model.pkl and features.pkl in the same folder as this app.py file."
    )
    st.stop()

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.title("🛒 Outlet AI")
    st.caption("Intelligent Sales Prediction")
    st.divider()

    st.subheader("🤖 Model")
    st.info("KNN Regression\n\nMachine Learning Model")

    st.divider()
    st.markdown("### 👩‍💻 Developer")
    st.write(f"**{AUTHOR_NAME}**")

# ============================================================
# HERO
# NOTE: Native Streamlit components are used here.
# No HTML tags are placed in the visible content.
# ============================================================
st.markdown('<div class="hero-card">', unsafe_allow_html=True)
st.markdown("## 🛒 Outlet Sales AI")
st.markdown(
    "### Intelligent Retail Sales Prediction using **KNN Regression**"
)
st.write("Predict expected outlet sales from product and outlet characteristics.")
st.markdown("</div>", unsafe_allow_html=True)

# ============================================================
# QUICK FEATURES
# ============================================================
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("🔮 Prediction", "Instant")

with c2:
    st.metric("🤖 Algorithm", "KNN")

with c3:
    st.metric("📊 Output", "Sales")

with c4:
    st.metric("⚡ Mode", "AI")

# ============================================================
# PRODUCT DETAILS
# ============================================================
st.subheader("📋 Product Details")

left, right = st.columns(2)

with left:
    item_weight = st.number_input(
        "⚖️ Item Weight", 0.1, 30.0, 12.0, 0.1
    )

    item_fat = st.selectbox(
        "🥗 Item Fat Content",
        ["Low Fat", "Regular"]
    )

    item_visibility = st.number_input(
        "👁️ Item Visibility",
        0.0, 1.0, 0.05, 0.001,
        format="%.4f"
    )

    item_mrp = st.number_input(
        "💰 Item MRP",
        0.0, 500.0, 100.0, 1.0
    )

with right:
    item_type = st.selectbox(
        "📦 Item Type",
        [
            "Baking Goods", "Breads", "Breakfast", "Canned", "Dairy",
            "Frozen Foods", "Fruits and Vegetables", "Hard Drinks",
            "Health and Hygiene", "Household", "Meat", "Others",
            "Seafood", "Snack Foods", "Soft Drinks", "Starchy Foods"
        ]
    )

    outlet_identifier = st.selectbox(
        "🏪 Outlet Identifier",
        [
            "OUT010", "OUT013", "OUT017", "OUT018", "OUT019",
            "OUT027", "OUT035", "OUT045", "OUT046", "OUT049"
        ]
    )

    outlet_year = st.number_input(
        "📅 Establishment Year",
        1980, 2026, 1999, 1
    )

# ============================================================
# OUTLET DETAILS
# ============================================================
st.subheader("🏪 Outlet Details")

c1, c2, c3 = st.columns(3)

with c1:
    outlet_size = st.selectbox(
        "📐 Outlet Size",
        ["Small", "Medium", "High"]
    )

with c2:
    outlet_location = st.selectbox(
        "📍 Location Type",
        ["Tier 1", "Tier 2", "Tier 3"]
    )

with c3:
    outlet_type = st.selectbox(
        "🏬 Outlet Type",
        [
            "Grocery Store",
            "Supermarket Type1",
            "Supermarket Type2",
            "Supermarket Type3"
        ]
    )

# ============================================================
# CREATE INPUT
# ============================================================
fat_mapping = {"Low Fat": 0, "Regular": 1}
size_mapping = {"Small": 0, "Medium": 1, "High": 2}
location_mapping = {"Tier 1": 0, "Tier 2": 1, "Tier 3": 2}

def create_input():
    data = pd.DataFrame(
        np.zeros((1, len(features))),
        columns=features
    )

    values = {
        "Item_Weight": item_weight,
        "Item_Fat_Content": fat_mapping[item_fat],
        "Item_Visibility": item_visibility,
        "Item_MRP": item_mrp,
        "Outlet_Establishment_Year": outlet_year,
        "Outlet_Size": size_mapping[outlet_size],
        "Outlet_Location_Type": location_mapping[outlet_location]
    }

    for column, value in values.items():
        if column in data.columns:
            data.loc[0, column] = value

    col = "Item_Type_" + item_type
    if col in data.columns:
        data.loc[0, col] = 1

    col = "Outlet_Identifier_" + outlet_identifier
    if col in data.columns:
        data.loc[0, col] = 1

    col = "Outlet_Type_" + outlet_type
    if col in data.columns:
        data.loc[0, col] = 1

    return data

# ============================================================
# PREDICT
# ============================================================
st.write("")
predict = st.button(
    "🚀  PREDICT OUTLET SALES",
    use_container_width=True
)

if predict:
    try:
        input_data = create_input()

        prediction = float(model.predict(input_data)[0])
        prediction = max(0.0, prediction)

        st.success("Prediction completed successfully! 🎉")

        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.write("### 🎯 Predicted Outlet Sales")
        st.markdown(
            f'<div class="result-value">₹ {prediction:,.2f}</div>',
            unsafe_allow_html=True
        )
        st.caption("KNN Regression Prediction")
        st.markdown("</div>", unsafe_allow_html=True)

        # Save history
        result = {
            "Date & Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Item Weight": item_weight,
            "Fat Content": item_fat,
            "Visibility": item_visibility,
            "Item Type": item_type,
            "MRP": item_mrp,
            "Outlet": outlet_identifier,
            "Year": outlet_year,
            "Outlet Size": outlet_size,
            "Location": outlet_location,
            "Outlet Type": outlet_type,
            "Predicted Sales": prediction
        }

        new_data = pd.DataFrame([result])

        if os.path.exists(HISTORY_FILE):
            new_data.to_csv(
                HISTORY_FILE,
                mode="a",
                header=False,
                index=False
            )
        else:
            new_data.to_csv(
                HISTORY_FILE,
                index=False
            )

    except Exception as e:
        st.error("Prediction failed.")
        st.warning(str(e))

# ============================================================
# FOOTER
# ============================================================
st.divider()
st.caption("🛒 Outlet Sales AI • KNN Regression • Machine Learning")
st.markdown(
    f'<div class="author">✨ Developed by {AUTHOR_NAME} ✨</div>',
    unsafe_allow_html=True
)
