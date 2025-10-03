from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Load trained model & encoders
model = joblib.load("medicine_model.joblib")
label_encoders = joblib.load("label_encoders.joblib")

app = FastAPI()

# Define input format
class MedicineInput(BaseModel):
    time_of_day: str
    day_type: str
    medicine_type: str
    past_adherence: float

@app.post("/predict")
def predict(input_data: MedicineInput):
    try:
        # Convert categorical inputs using saved encoders
        time_encoded = label_encoders["time_of_day"].transform([input_data.time_of_day])[0]
        day_encoded = label_encoders["day_type"].transform([input_data.day_type])[0]
        med_encoded = label_encoders["medicine_type"].transform([input_data.medicine_type])[0]

        # Create feature array
        features = np.array([[time_encoded, day_encoded, med_encoded, input_data.past_adherence]])

        # Make prediction
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1]  # probability of missing

        return {
            "missed_prediction": int(prediction),
            "probability_of_missing": round(float(probability), 3)
        }
    except Exception as e:
        return {"error": str(e)}
