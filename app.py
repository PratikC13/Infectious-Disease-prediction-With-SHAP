from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import shap
import numpy as np

# Load model and column names
model = joblib.load("rf_disease_model.joblib")
X_test_columns = joblib.load("X_test_columns.joblib")

# Initialize SHAP explainer
explainer = shap.TreeExplainer(model)

app = FastAPI(title="Disease Prediction API with SHAP")

class SymptomInput(BaseModel):
    symptoms: list[str]

@app.post("/predict_with_shap")
def predict_with_shap(data: SymptomInput):
    user_symptoms = data.symptoms

    # Filter out unknown symptoms automatically
    valid_symptoms = [sym for sym in user_symptoms if sym in X_test_columns]

    if not valid_symptoms:
        return {"error": "No valid symptoms provided. Please enter at least one symptom."}

    # Create binary input vector
    patient_input = [0] * len(X_test_columns)
    for symptom in valid_symptoms:
        idx = X_test_columns.index(symptom)
        patient_input[idx] = 1

    # Make prediction
    prediction = model.predict([patient_input])[0]

    # Get SHAP values
    shap_values = explainer.shap_values(np.array([patient_input]))

    # Handle multiclass vs binary
    if isinstance(shap_values, list):
        pred_class_index = list(model.classes_).index(prediction)
        shap_vals_for_pred = shap_values[pred_class_index][0]
    else:
        shap_vals_for_pred = shap_values[0]

    # Compute SHAP importance for provided symptoms safely
    user_symptom_vals = {}
    for symptom in valid_symptoms:
        idx = X_test_columns.index(symptom)
        val = shap_vals_for_pred[idx]

        # Ensure val is a scalar
        if isinstance(val, np.ndarray):
            if val.size == 1:
                val = val.item()
            else:
                val = float(np.sum(val))
        user_symptom_vals[symptom] = abs(float(val))

    # Normalize to percentage
    total_val = sum(user_symptom_vals.values())
    importance = {
        symptom: (val / total_val) * 100 if total_val != 0 else 0
        for symptom, val in user_symptom_vals.items()
    }

    # Return JSON
    return {
        "prediction": str(prediction),
        "symptom_importance": importance
    }
