"""
Script for feature engineering: normalization of numerical features and one-hot encoding of categorical features.
All transformers are saved for reproducibility and future inference.
"""
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

SEED = 42
# Always resolve paths relative to project root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
PROCESSED_DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'processed')
TRAIN_PATH = os.path.join(PROCESSED_DATA_DIR, 'train.csv')
TEST_PATH = os.path.join(PROCESSED_DATA_DIR, 'test.csv')
FEATURED_TRAIN_PATH = os.path.join(PROCESSED_DATA_DIR, 'train_features.csv')
FEATURED_TEST_PATH = os.path.join(PROCESSED_DATA_DIR, 'test_features.csv')
PIPELINE_PATH = os.path.join(PROCESSED_DATA_DIR, 'feature_pipeline.joblib')

TARGET = 'income'

# Columns
NUMERIC_FEATURES = ['age', 'fnlwgt', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week']
CATEGORICAL_FEATURES = ['workclass', 'education', 'marital-status', 'occupation', 'relationship', 'race', 'sex', 'native-country']

def load_data(path):
    return pd.read_csv(path)

def build_pipeline():
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, NUMERIC_FEATURES),
            ('cat', categorical_transformer, CATEGORICAL_FEATURES)
        ]
    )
    pipeline = Pipeline([
        ('preprocessor', preprocessor)
    ])
    return pipeline

def main():
    train = load_data(TRAIN_PATH)
    test = load_data(TEST_PATH)
    X_train = train.drop(TARGET, axis=1)
    y_train = train[TARGET]
    X_test = test.drop(TARGET, axis=1)
    y_test = test[TARGET]

    pipeline = build_pipeline()
    X_train_transformed = pipeline.fit_transform(X_train)
    X_test_transformed = pipeline.transform(X_test)

    # Convert to dense if sparse
    if hasattr(X_train_transformed, 'toarray'):
        X_train_transformed = X_train_transformed.toarray()
    if hasattr(X_test_transformed, 'toarray'):
        X_test_transformed = X_test_transformed.toarray()

    # Get feature names
    preprocessor = pipeline.named_steps['preprocessor']
    num_names = NUMERIC_FEATURES
    cat_names = preprocessor.named_transformers_['cat'].get_feature_names_out(CATEGORICAL_FEATURES)
    feature_names = list(num_names) + list(cat_names)

    train_features = pd.DataFrame(X_train_transformed, columns=feature_names)
    test_features = pd.DataFrame(X_test_transformed, columns=feature_names)
    train_features[TARGET] = y_train.values
    test_features[TARGET] = y_test.values
    train_features.to_csv(FEATURED_TRAIN_PATH, index=False)
    test_features.to_csv(FEATURED_TEST_PATH, index=False)

    # Save pipeline for inference
    joblib.dump(pipeline, PIPELINE_PATH)
    print(f"Feature engineering complete. Pipeline saved to {PIPELINE_PATH}")

if __name__ == "__main__":
    main()
