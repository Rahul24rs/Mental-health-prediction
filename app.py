from flask import Flask, render_template, request, jsonify, session
import json
import os
import pandas as pd
from catboost import CatBoostClassifier
from catboost import Pool
import openai

app = Flask(__name__)
app.secret_key = "SUPER_SECRET_KEY"
app.jinja_env.globals.update(zip=zip)

EDA_ARTIFACTS = {}
TRAINING_RESULTS = {}
CATBOOST_MODEL = None

##############################
# OpenAI API Configuration
##############################
openai.api_key = ""  # Replace with your OpenAI API key

def startup_load_eda_and_model():
    global EDA_ARTIFACTS, TRAINING_RESULTS, CATBOOST_MODEL

    eda_json_path = "data/eda_previews.json"
    if os.path.exists(eda_json_path):
        with open(eda_json_path, "r", encoding="utf-8") as f:
            EDA_ARTIFACTS = json.load(f)
    else:
        EDA_ARTIFACTS = {
            "raw_preview": "",
            "cleaned_preview": "",
            "missing_before": "",
            "missing_after": "",
            "eda_plots": {}
        }

    train_json_path = "models/training_results.json"
    if os.path.exists(train_json_path):
        with open(train_json_path, "r", encoding="utf-8") as f:
            TRAINING_RESULTS = json.load(f)
    else:
        TRAINING_RESULTS = {
            "accuracy": None,
            "feature_importances": [],
            "feature_names": []
        }

    model_path = "models/catboost_model.cbm"
    if os.path.exists(model_path):
        cb_model = CatBoostClassifier()
        cb_model.load_model(model_path)
        CATBOOST_MODEL = cb_model
    else:
        CATBOOST_MODEL = None

startup_load_eda_and_model()

@app.route("/")
def eda_page():
    raw_data_html = EDA_ARTIFACTS.get("raw_preview", "")
    cleaned_data_html = EDA_ARTIFACTS.get("cleaned_preview", "")
    missing_before_html = EDA_ARTIFACTS.get("missing_before", "")
    missing_after_html = EDA_ARTIFACTS.get("missing_after", "")
    eda_plots = EDA_ARTIFACTS.get("eda_plots", {})
    return render_template(
        "eda.html",
        raw_data=raw_data_html,
        cleaned_data=cleaned_data_html,
        missing_before=missing_before_html,
        missing_after=missing_after_html,
        eda_plots=eda_plots
    )

@app.route("/train")
def train_page():
    accuracy = TRAINING_RESULTS.get("accuracy", None)
    feature_names = TRAINING_RESULTS.get("feature_names", [])
    feature_importances = TRAINING_RESULTS.get("feature_importances", [])
    zipped_features = list(zip(feature_names, feature_importances))
    return render_template(
        "train.html",
        results=TRAINING_RESULTS,
        zipped_features=zipped_features,
        accuracy=accuracy
    )

# -------------------------------------------------------------------------------
# Form-Based Workflow Endpoints
# -------------------------------------------------------------------------------
@app.route("/form", methods=["GET"])
def form_page():
    """
    Renders a form-based page for data collection.
    Create a template called 'form.html' with the necessary input fields.
    """
    return render_template("form.html")

@app.route("/predict_form", methods=["POST"])
def predict_form():
    """
    Receives structured data from the form (as JSON), builds a DataFrame,
    and runs the CatBoost model to return a prediction.
    """
    data = request.get_json()

    fields = [
        "Age", "Gender", "City", "Working Professional or Student", "Profession",
        "Academic Pressure", "Work Pressure", "CGPA", "Study Satisfaction",
        "Job Satisfaction", "Sleep Duration", "Dietary Habits", "Degree",
        "Have you ever had suicidal thoughts ?",  # Important: space before ?
        "Work/Study Hours", "Financial Stress", "Family History of Mental Illness"
    ]

    # Define which fields are numeric
    numeric_fields = [
        "Age", "Academic Pressure", "Work Pressure", "CGPA", "Study Satisfaction",
        "Job Satisfaction", "Sleep Duration", "Work/Study Hours", "Financial Stress"
    ]

    # All other fields are categorical
    categorical_fields = [f for f in fields if f not in numeric_fields]

    # Build final data dict
    final_data = {}
    for f in fields:
        val = data.get(f)
        if f in numeric_fields:
            try:
                final_data[f] = float(val)
            except (ValueError, TypeError):
                final_data[f] = 0.0  # fallback
        else:
            final_data[f] = str(val) if val else "Unknown"

    # Build DataFrame
    df = pd.DataFrame([final_data], columns=fields)

    # Make sure all types are enforced properly
    df[numeric_fields] = df[numeric_fields].apply(pd.to_numeric, errors="coerce").fillna(0)
    df[categorical_fields] = df[categorical_fields].astype(str)

    # Create CatBoost Pool and predict
    if CATBOOST_MODEL is None:
        return jsonify({"error": "Model not loaded. Please train or load the model first."}), 400

    try:
        pool = Pool(data=df, cat_features=categorical_fields)
        pred = CATBOOST_MODEL.predict(pool)[0]
        prob = CATBOOST_MODEL.predict_proba(pool)[0][1]
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

    result = "Depressed" if pred == 1 else "Not Depressed"
    return jsonify({
        "prediction": result,
        "probability": round(float(prob), 4)
    })

@app.route("/explanation", methods=["POST"])
def generate_explanation():
    import openai  # Ensure openai is installed and imported
    data = request.get_json()

    user_inputs = "\n".join([f"{k}: {v}" for k, v in data.items()])
    prompt = f"""
    A user submitted the following data for depression prediction:
    {user_inputs}

    Please explain the prediction result in simple, supportive language.
    Mention any possible mental health indicators based on the inputs and
    suggest helpful actions if needed.
    """

    try:
        response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=300
        )
        explanation = response.choices[0].message.content
        return jsonify({"explanation": explanation})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    
@app.route("/chat", methods=["POST"])
def chat():
    import openai
    messages = request.get_json().get("messages", [])

    try:
        response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=messages,
            temperature=0.7,
            max_tokens=300
        )
        reply = response.choices[0].message.content
        return jsonify({"reply": reply})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# -------------------------------------------------------------------------------
# Entry Point
# -------------------------------------------------------------------------------
if __name__ == "__main__":
    from waitress import serve
    serve(app, host="0.0.0.0", port=5000)