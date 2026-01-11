import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import os
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from sklearn.preprocessing import StandardScaler

# ----------------------------------
# Force white background (UI only)
# ----------------------------------
st.set_page_config(
    page_title="Multimodal Spam Detector",
    layout="centered"
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: white;
        color: black;
    }
    h1, h2, h3, h4, h5, h6, p, label {
        color: black !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ----------------------------------
# TensorFlow hardening
# ----------------------------------
tf.keras.backend.clear_session()

# ----------------------------------
# Cache models (prevents reload crash)
# ----------------------------------
@st.cache_resource
def load_models():
    gbm = joblib.load("header_gbm_model.pkl")
    lstm = load_model("url_lstm_model.h5", compile=False)
    meta = joblib.load("meta_model.pkl") if os.path.exists("meta_model.pkl") else None
    return gbm, lstm, meta

gbm_model, lstm_model, meta_model = load_models()

# ----------------------------------
# Rebuild tokenizer + scaler
# (EXACTLY like fusion model)
# ----------------------------------
@st.cache_resource
def load_preprocessors():
    df = pd.read_csv("fused_header_url_dataset.csv")

    def tokenize_url(url):
        return ' '.join(re.split(r'[\/\.\-\?\=\&\_]', str(url)))

    df["url_tokens"] = df["url"].apply(tokenize_url)

    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(df["url_tokens"])

    scaler = StandardScaler()
    header_features = df[["ip_count", "unverified_ip", "hop_count", "sender_domain", "mime_charset"]]
    scaler.fit(header_features)

    return tokenizer, scaler, tokenize_url

tokenizer, scaler, tokenize_url = load_preprocessors()

# ----------------------------------
# UI
# ----------------------------------
st.title("🛡️ Multimodal Spam Detection System")

st.subheader("URL Input")
url = st.text_input("Enter URL to analyze")

st.subheader("Header Features")
ip_count = st.number_input("IP Count", min_value=0, value=1)
unverified_ip = st.number_input("Unverified IP Count", min_value=0, value=0)
hop_count = st.number_input("Hop Count", min_value=0, value=2)
sender_domain = st.number_input("Sender Domain Score", value=1)
mime_charset = st.number_input("MIME Charset Score", value=1)

# ----------------------------------
# Prediction
# ----------------------------------
if st.button("Detect Spam"):
    if not url.strip():
        st.warning("Please enter a URL.")
    else:
        # ----- Header inference -----
        header_input = np.array([[ip_count, unverified_ip, hop_count, sender_domain, mime_charset]])
        header_scaled = scaler.transform(header_input)
        gbm_score = gbm_model.predict_proba(header_scaled)[:, 1][0]

        # ----- URL inference -----
        url_tokens = tokenize_url(url)
        seq = tokenizer.texts_to_sequences([url_tokens])
        url_padded = pad_sequences(seq, maxlen=50)
        lstm_score = float(lstm_model.predict(url_padded, verbose=0).flatten()[0])

        # ----- Meta inference -----
        meta_input = np.array([[gbm_score, lstm_score]])

        if meta_model:
            spam_prob = meta_model.predict_proba(meta_input)[0][1]
        else:
            spam_prob = (gbm_score + lstm_score) / 2  # fallback

        label = "🚨 SPAM" if spam_prob > 0.5 else "✅ NOT SPAM"

        # ----------------------------------
        # Output
        # ----------------------------------
        st.markdown("## Result")
        st.metric("Prediction", label)
        st.metric("Spam Probability", f"{spam_prob:.2%}")

        if lstm_score > gbm_score:
            st.info("Primary Signal: URL Structure Analysis")
        else:
            st.info("Primary Signal: Email Header Anomalies")

        with st.expander("Model Scores"):
            st.write(f"Header Model Score: `{gbm_score:.4f}`")
            st.write(f"URL Model Score: `{lstm_score:.4f}`")
