import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import json

DATA_PATH = "data/depression_dataset.csv"
CLEANED_DATA_PATH = "data/cleaned_depression_dataset.csv"

# Ensure static folder for saving plots, if not exist
os.makedirs("static", exist_ok=True)
# Ensure data folder for storing EDA previews, if not exist
os.makedirs("data", exist_ok=True)

def load_data():
    """Load the original dataset."""
    return pd.read_csv(DATA_PATH)

def handle_missing_values(data):
    """
    Split the dataset into students & professionals, fill relevant columns
    with mean or placeholders.
    """
    students = data[data['Working Professional or Student'] == 'Student'].copy()
    professionals = data[data['Working Professional or Student'] == 'Working Professional'].copy()

    # Handle missing values for students
    students['Academic Pressure'] = students['Academic Pressure'].fillna(students['Academic Pressure'].mean())
    students['CGPA'] = students['CGPA'].fillna(students['CGPA'].mean())
    students['Study Satisfaction'] = students['Study Satisfaction'].fillna(students['Study Satisfaction'].mean())
    students['Work Pressure'] = students['Work Pressure'].fillna(0)
    students['Job Satisfaction'] = students['Job Satisfaction'].fillna(0)
    students['Profession'] = students['Profession'].fillna("Student")

    # Handle missing values for professionals
    professionals['Work Pressure'] = professionals['Work Pressure'].fillna(professionals['Work Pressure'].mean())
    professionals['Job Satisfaction'] = professionals['Job Satisfaction'].fillna(professionals['Job Satisfaction'].mean())
    professionals['Academic Pressure'] = professionals['Academic Pressure'].fillna(0)
    professionals['CGPA'] = professionals['CGPA'].fillna(0)
    professionals['Study Satisfaction'] = professionals['Study Satisfaction'].fillna(0)
    professionals['Profession'] = professionals['Profession'].fillna("Others")

    return pd.concat([students, professionals])

def process_sleep_duration(value):
    """Convert textual Sleep Duration entries to a numeric average."""
    import pandas as pd
    if pd.isnull(value):
        return None
    value = value.lower()
    if '-' in value:
        parts = value.replace('hours', '').strip().split('-')
        return (float(parts[0]) + float(parts[1])) / 2
    elif 'more than' in value:
        number = value.replace('more than', '').replace('hours', '').strip()
        return float(number) + 0.5
    elif 'less than' in value:
        number = value.replace('less than', '').replace('hours', '').strip()
        return float(number) - 0.5
    elif 'hours' in value:
        return float(value.replace('hours', '').strip())
    else:
        return None

def clean_data(df):
    """Preprocess the dataset by handling missing values and feature transformations."""
    # Missing before
    missing_before = df.isnull().sum()
    missing_before = missing_before[missing_before > 0].reset_index()
    missing_before.columns = ["Column", "Missing Count"]

    # Handle missing
    df = handle_missing_values(df)

    # Convert Sleep Duration
    df['Sleep Duration'] = df['Sleep Duration'].apply(process_sleep_duration)

    # Missing after
    missing_after = df.isnull().sum()
    missing_after = missing_after[missing_after > 0].reset_index()
    missing_after.columns = ["Column", "Missing Count"]

    # Save cleaned dataset
    df.to_csv(CLEANED_DATA_PATH, index=False)

    return df, missing_before, missing_after

def generate_eda_visualizations(df):
    """
    Generate and save multiple EDA plots as images, 
    but store only the FILENAME (no 'static/' prefix) in the returned dict.
    """
    plots = {}

    # 1. Depression Prevalence
    plt.figure(figsize=(6, 4))
    sns.countplot(x=df["Depression"])
    plt.title("Number of Individuals with and without Depression")
    # Save to static folder but only store the filename
    prevalence_filename = "depression_prevalence.png"
    prevalence_fullpath = os.path.join("static", prevalence_filename)
    plt.savefig(prevalence_fullpath, bbox_inches='tight')
    plots["depression_prevalence"] = prevalence_filename
    plt.close()

    # 2. Age vs. Depression
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=df, x='Depression', y='Age', palette="viridis")
    plt.title("Age by Depression Status")
    age_vs_dep_filename = "age_vs_depression.png"
    age_vs_dep_fullpath = os.path.join("static", age_vs_dep_filename)
    plt.savefig(age_vs_dep_fullpath, bbox_inches='tight')
    plots["age_vs_depression"] = age_vs_dep_filename
    plt.close()

    # 3. Sleep Duration vs. Depression
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=df, x='Depression', y='Sleep Duration', palette="viridis")
    plt.title("Sleep Duration by Depression Status")
    sleep_vs_dep_filename = "sleep_vs_depression.png"
    sleep_vs_dep_fullpath = os.path.join("static", sleep_vs_dep_filename)
    plt.savefig(sleep_vs_dep_fullpath, bbox_inches='tight')
    plots["sleep_vs_depression"] = sleep_vs_dep_filename
    plt.close()

    # 4. Job Satisfaction vs. Depression (Working Professionals Only)
    professionals = df[df['Working Professional or Student'] == 'Working Professional']
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=professionals, x='Depression', y='Job Satisfaction', palette="viridis")
    plt.title("Job Satisfaction by Depression Status (Working Professionals Only)")
    job_sat_filename = "job_satisfaction_vs_depression.png"
    job_sat_fullpath = os.path.join("static", job_sat_filename)
    plt.savefig(job_sat_fullpath, bbox_inches='tight')
    plots["job_satisfaction_vs_depression"] = job_sat_filename
    plt.close()

    # 5. Academic Pressure vs. Depression (Students Only)
    students = df[df['Working Professional or Student'] == 'Student']
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=students, x='Depression', y='Academic Pressure', palette="viridis")
    plt.title("Academic Pressure by Depression Status (Students Only)")
    academic_pres_filename = "academic_pressure_vs_depression.png"
    academic_pres_fullpath = os.path.join("static", academic_pres_filename)
    plt.savefig(academic_pres_fullpath, bbox_inches='tight')
    plots["academic_pressure_vs_depression"] = academic_pres_filename
    plt.close()

    return plots

def run_eda_pipeline():
    """
    Full pipeline that:
      1. Loads the data
      2. Cleans it
      3. Generates EDA plots
      4. Saves small data previews and missing-value info (optional)
      5. Writes a single JSON with all EDA artifacts (data/eda_previews.json)
      6. Returns a dictionary with references to these artifacts
    """
    print("Loading data...")
    raw_df = load_data()

    print("Cleaning data...")
    cleaned_df, missing_before_df, missing_after_df = clean_data(raw_df)

    print("Generating EDA plots...")
    eda_plots = generate_eda_visualizations(cleaned_df)

    # Generate small previews or missing info as HTML strings
    raw_preview_html = raw_df.head(5).to_html(classes="table table-bordered")
    cleaned_preview_html = cleaned_df.head(5).to_html(classes="table table-bordered")
    missing_before_html = missing_before_df.to_html(classes="table table-bordered") if not missing_before_df.empty else ""
    missing_after_html = missing_after_df.to_html(classes="table table-bordered") if not missing_after_df.empty else ""

    # (Optional) Save these HTML fragments individually:
    with open("data/raw_preview.html", "w", encoding="utf-8") as f:
        f.write(raw_preview_html)
    with open("data/cleaned_preview.html", "w", encoding="utf-8") as f:
        f.write(cleaned_preview_html)
    with open("data/missing_before.html", "w", encoding="utf-8") as f:
        f.write(missing_before_html)
    with open("data/missing_after.html", "w", encoding="utf-8") as f:
        f.write(missing_after_html)

    # Create a single dictionary for easy loading in Flask
    eda_artifacts = {
        "raw_preview": raw_preview_html,
        "cleaned_preview": cleaned_preview_html,
        "missing_before": missing_before_html,
        "missing_after": missing_after_html,
        "eda_plots": eda_plots
    }

    # Write this dictionary to JSON
    # e.g., data/eda_previews.json
    eda_json_path = "data/eda_previews.json"
    with open(eda_json_path, "w", encoding="utf-8") as f:
        json.dump(eda_artifacts, f, indent=2)

    print(f"Saved EDA artifacts to {eda_json_path}")
    print("Done.")

    # Return the dictionary if needed
    return eda_artifacts

if __name__ == "__main__":
    artifacts = run_eda_pipeline()
    print("EDA pipeline complete. Final dictionary:\n", artifacts)
