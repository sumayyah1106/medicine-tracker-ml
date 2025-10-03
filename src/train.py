import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report
import joblib

# Load processed data
df = pd.read_csv("data/processed.csv")

# Features & label
X = df.drop(columns=["user_id","missed"])
y = df["missed"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

# Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_proba = model.predict_proba(X_test)[:,1]
print("ROC AUC:", roc_auc_score(y_test, y_proba))
print(classification_report(y_test, (y_proba > 0.5).astype(int)))

# Save model
joblib.dump(model, "data/adherence_model.joblib")
print("✅ Model trained and saved at data/adherence_model.joblib")
