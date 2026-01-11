import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


df = pd.read_csv(r"C:\Users\bodav\OneDrive\Desktop\Mini-2\data.csv")


df_benign = df[df["result"] == 0].head(30000)
df_malicious = df[df["result"] == 1].tail(30000)
df_subset = pd.concat([df_benign, df_malicious], ignore_index=True)


def tokenize_url(url):
    return ' '.join(re.split(r'[\/\.\-\?\=\&\_]', url))

df_subset["url_tokens"] = df_subset["url"].apply(tokenize_url)


tokenizer = Tokenizer()
tokenizer.fit_on_texts(df_subset["url_tokens"])
sequences = tokenizer.texts_to_sequences(df_subset["url_tokens"])


max_len = 50
X = pad_sequences(sequences, maxlen=max_len)
y = df_subset["result"].values


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


model = Sequential([
    Embedding(input_dim=len(tokenizer.word_index)+1, output_dim=64, input_length=max_len),
    LSTM(64),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])


model.fit(X_train, y_train, batch_size=256, epochs=2, validation_split=0.2)


model.save("url_lstm_model.h5")


y_pred = (model.predict(X_test) > 0.5).astype("int32")
print("Classification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Benign", "Malicious"])
disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix - URL LSTM Classifier")
plt.tight_layout()
plt.show()
