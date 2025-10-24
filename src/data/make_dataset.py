"""
Script for loading, cleaning, transforming, and saving the Adult Income dataset.
Follows best practices for reproducibility and modularity.
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

SEED = 42  # Fixed seed for reproducibility
RAW_DATA_PATH = os.path.join('data', 'adult', 'adult.data')
PROCESSED_DATA_DIR = os.path.join('data', 'processed')
TRAIN_PATH = os.path.join(PROCESSED_DATA_DIR, 'train.csv')
TEST_PATH = os.path.join(PROCESSED_DATA_DIR, 'test.csv')

COLUMN_NAMES = [
    'age', 'workclass', 'fnlwgt', 'education', 'education-num', 'marital-status',
    'occupation', 'relationship', 'race', 'sex', 'capital-gain', 'capital-loss',
    'hours-per-week', 'native-country', 'income'
]

def load_data(path):
    return pd.read_csv(path, names=COLUMN_NAMES, sep=',', skipinitialspace=True)

def clean_data(df):
    # Remove rows with missing values marked as '?'
    for col in df.columns:
        df = df[df[col] != '?']
    return df.reset_index(drop=True)

def save_data(df, path):
    df.to_csv(path, index=False)

def main():
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    data = load_data(RAW_DATA_PATH)
    data = clean_data(data)
    # Stratified split for reproducibility
    train, test = train_test_split(
        data, test_size=0.2, random_state=SEED, stratify=data['income']
    )
    save_data(train, TRAIN_PATH)
    save_data(test, TEST_PATH)
    print(f"Train shape: {train.shape}, Test shape: {test.shape}")

if __name__ == "__main__":
    main()
