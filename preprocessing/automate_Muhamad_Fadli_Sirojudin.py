"""
=================================================
AUTOMATED DATA PREPROCESSING
Customer Churn Prediction

Author  : Muhamad Fadli Sirojudin
Project : Membangun Sistem Machine Learning
=================================================
"""

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(file_path):
    print("Loading dataset...")
    df = pd.read_csv(file_path)

    print(f"Dataset loaded successfully.")
    print(f"Shape: {df.shape}")

    return df

def remove_identifier(df):
    print("Removing customerID...")

    df = df.drop("customerID", axis=1)

    return df

def convert_totalcharges(df):
    print("Converting TotalCharges to numeric...")

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    return df

def handle_missing_values(df):
    missing_before = df.isnull().sum().sum()

    print(f"Missing values before cleaning: {missing_before}")

    df = df.dropna()

    missing_after = df.isnull().sum().sum()

    print(f"Missing values after cleaning : {missing_after}")

    return df

def encode_target(df):
    print("Encoding target column...")

    df["Churn"] = df["Churn"].map(
        {
            "No": 0,
            "Yes": 1
        }
    )

    return df

def encode_categorical_features(df):
    print("Applying One-Hot Encoding...")

    categorical_cols = df.select_dtypes(
        include=["object"]
    ).columns.tolist()

    df = pd.get_dummies(
        df,
        columns=categorical_cols,
        drop_first=True
    )

    return df

def scale_features(df):
    print("Applying Feature Scaling...")

    scaler = StandardScaler()

    numeric_features = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    df[numeric_features] = scaler.fit_transform(
        df[numeric_features]
    )

    return df

def save_dataset(df, output_path):
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False
    )

    print("\nProcessed dataset saved successfully.")
    print(f"Location : {output_path}")
    print(f"Shape    : {df.shape}")


# =================================================
# MAIN PIPELINE
# =================================================
def preprocessing_pipeline(input_file, output_file):
    """
    Menjalankan seluruh tahapan preprocessing.
    """

    df = load_data(input_file)

    df = remove_identifier(df)

    df = convert_totalcharges(df)

    df = handle_missing_values(df)

    df = encode_target(df)

    df = encode_categorical_features(df)

    df = scale_features(df)

    save_dataset(df, output_file)

    return df


# =================================================
# MAIN
# =================================================
def main():

    base_dir = Path(__file__).resolve().parent

    input_file = (
        base_dir.parent
        / "dataset_raw"
        / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )

    output_file = (
        base_dir
        / "dataset_preprocessing"
        / "telco_churn_processed.csv"
    )

    print("=" * 50)
    print("TELCO CUSTOMER CHURN PREPROCESSING")
    print("=" * 50)

    preprocessing_pipeline(
        input_file=input_file,
        output_file=output_file
    )

    print("\nPreprocessing completed successfully!")
    print("=" * 50)


if __name__ == "__main__":
    main()