import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 1. Load dataset
df = pd.read_csv("medicine_logs.csv")
print("✅ Dataset loaded. Shape:", df.shape)

# 2. Encode categorical features
label_encoders = {}
for col in ["time_of_day", "day_type", "medicine_type"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# 3. Split data
X = df.drop("missed", axis=1)
y = df["missed"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# 5. Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("✅ Model trained. Accuracy:", round(acc, 3))
print(classification_report(y_test, y_pred))

# 6. Save model and encoders
joblib.dump(model, "medicine_model.joblib")
joblib.dump(label_encoders, "label_encoders.joblib")

print("✅ Model and encoders saved.")
