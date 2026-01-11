import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
import joblib  
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

df = pd.read_csv("processed_header_features.csv")

top_features = ["ip_count", "unverified_ip", "hop_count", "sender_domain", "mime_charset"]
X = df[top_features]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = lgb.LGBMClassifier(random_state=42)
model.fit(X_train, y_train)

joblib.dump(model, "header_gbm_model.pkl")

y_pred = model.predict(X_test)
print("Classification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Not Spam", "Spam"])
disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix - Top Features Only")
plt.tight_layout()
plt.show()
