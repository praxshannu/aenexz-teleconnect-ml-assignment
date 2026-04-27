import pandas as pd
import numpy as np
import os

def load_and_preprocess_data(input_path: str, output_path: str):
    """
    Ingests raw data, formats columns, imputes missing values, 
    and saves the processed dataset.
    """
    # 1. Ingestion
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    initial_shape = df.shape
    
    # 2. Formatting
    # TotalCharges is loaded as object/string due to empty spaces
    print("Formatting TotalCharges to numeric...")
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # Calculate missing values
    missing_count = df['TotalCharges'].isna().sum()
    print(f"Missing values found in TotalCharges: {missing_count}")
    
    # 3. Imputation
    if missing_count > 0:
        # Calculate median of TotalCharges
        median_total_charges = df['TotalCharges'].median()
        print(f"Imputing missing values with median: {median_total_charges:.2f}")
        df['TotalCharges'] = df['TotalCharges'].fillna(median_total_charges)
    
    # Ensure no other columns have missing values
    total_missing = df.isna().sum().sum()
    print(f"Total missing values remaining across dataframe: {total_missing}")
    
    # 4. Save processed dataset
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Processed data saved to {output_path}")
    
    return initial_shape, missing_count, df['TotalCharges'].median()

if __name__ == "__main__":
    input_file = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    output_file = "data/processed/WA_Fn-UseC_-Telco-Customer-Churn_processed.csv"
    load_and_preprocess_data(input_file, output_file)
