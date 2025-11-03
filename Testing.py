# modular_testing_live.py

import requests
import pandas as pd

# Load your test cases CSV
# The CSV should have columns: Test_Case, Symptoms, Expected_Prediction, Test_Type
test_csv_path = "Testing.csv"
df = pd.read_csv(r"C:\Users\prati\OneDrive\Desktop\Final Year Project\Final ML Model\modular_testing_cases.csv")

# API endpoint
API_URL = "http://127.0.0.1:8000/predict_with_shap"  # Replace with your uvicorn URL

# Prepare results list
results = []

for index, row in df.iterrows():
    test_case = row["Test_Case"]
    symptoms = [s.strip() for s in row["Symptoms"].split(",") if s.strip()]
    expected = row.get("Expected_Prediction", "")
    test_type = row.get("Test_Type", "blackbox")

    try:
        # 🔹 Call the API
        response = requests.post(API_URL, json={"symptoms": symptoms})
        
        # 🔹 Check for HTTP errors
        response.raise_for_status()
        data = response.json()
        predicted = data.get("prediction", "Error")
        symptom_importance = data.get("symptom_importance", {})

        # 🔹 Determine Pass/Fail
        if expected:  # validation/unit/system tests
            result = "Pass" if predicted == expected else "Fail"
        else:  # blackbox testing
            result = "N/A"

    except requests.exceptions.RequestException as e:
        predicted = "API_Error"
        symptom_importance = {}
        result = f"Error: {str(e)}"

    # 🔹 Append results
    results.append({
        "Test_Case": test_case,
        "Symptoms": ",".join(symptoms),
        "Expected_Prediction": expected,
        "Test_Type": test_type,
        "Predicted": predicted,
        "Result": result,
        "Symptom_Importance": symptom_importance
    })

# Save to Excel
output_file = "Testing_Results.xlsx"
results_df = pd.DataFrame(results)
results_df.to_excel(output_file, index=False)
print(f"Testing completed! Results saved to {output_file}")
