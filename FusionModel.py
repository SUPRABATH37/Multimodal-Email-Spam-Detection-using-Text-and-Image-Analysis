import pandas as pd
import numpy as np
import joblib
import re
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


df = pd.read_csv("fused_header_url_dataset.csv")


gbm_model = joblib.load("header_gbm_model.pkl")
lstm_model = load_model("url_lstm_model.h5")


header_features = df[["ip_count", "unverified_ip", "hop_count", "sender_domain", "mime_charset"]].values
scaler = StandardScaler()
X_header = scaler.fit_transform(header_features)


def tokenize_url(url):
    return ' '.join(re.split(r'[\/\.\-\?\=\&\_]', str(url)))

df["url_tokens"] = df["url"].apply(tokenize_url)


tokenizer = Tokenizer()
tokenizer.fit_on_texts(df["url_tokens"])
sequences = tokenizer.texts_to_sequences(df["url_tokens"])
X_url = pad_sequences(sequences, maxlen=50)


gbm_scores = gbm_model.predict_proba(X_header)[:, 1]
lstm_scores = lstm_model.predict(X_url).flatten()


meta_df = pd.DataFrame({
    "gbm_score": gbm_scores,
    "lstm_score": lstm_scores,
    "label": df["label"]
})

X_meta = meta_df[["gbm_score", "lstm_score"]]
y_meta = meta_df["label"]


X_train, X_test, y_train, y_test = train_test_split(X_meta, y_meta, test_size=0.2, random_state=42)

meta_model = LogisticRegression()
meta_model.fit(X_train, y_train)


y_pred = meta_model.predict(X_test)
print("Classification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Benign", "Malicious"])
disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix - Ensemble Meta Classifier")
plt.tight_layout()
plt.show()
