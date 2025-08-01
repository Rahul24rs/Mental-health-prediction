import pandas as pd
from catboost import CatBoostClassifier

MODEL_SAVE_PATH = "models/catboost_model.cbm"

# Load the model
model = CatBoostClassifier()
model.load_model(MODEL_SAVE_PATH)

# Example new data
new_individual = {
    "Gender": ["female"],
    "Age": [25],
    "City": ["New York"],
    "Working Professional or Student": ["Working Professional"],
    "Profession": ["Engineer"],
    "Academic Pressure": [0],   # numeric
    "Work Pressure": [5],      # numeric
    "CGPA": [0],               # numeric or 0 if not relevant
    "Study Satisfaction": [0], # numeric
    "Job Satisfaction": [1],   # numeric
    "Sleep Duration": [4],     # numeric
    "Dietary Habits": ["Unhealthy"],
    "Degree": ["Bachelor"],
    "Have you ever had suicidal thoughts ?": ["Yes"],
    "Work/Study Hours": [10],
    "Financial Stress": [5],
    "Family History of Mental Illness": ["No"]
}

new_df = pd.DataFrame(new_individual)

# Make sure to match the preprocessing from training (e.g., convert object columns to string)
for col in new_df.columns:
    if new_df[col].dtype == 'object':
        new_df[col] = new_df[col].astype(str)

# Predict
prediction = model.predict(new_df)
prediction_proba = model.predict_proba(new_df)

print("Predicted class (0 = Not Depressed, 1 = Depressed):", prediction[0])
print("Prediction probabilities:", prediction_proba[0])
