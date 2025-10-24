"""
Inference script for applying trained models to new data.
Loads preprocessing pipeline and model, outputs predictions.
"""
import os
import pandas as pd
import joblib
import argparse

TARGET = 'income'


def main(data_path, feature_preprocessor, model_name, selector_name, resultfolder):
    
    # Load new data
    data = pd.read_csv(data_path)
    if TARGET in data.columns:
        X_new = data.drop(TARGET, axis=1)
    else:
        X_new = data
        
    pipeline = joblib.load(feature_preprocessor)

    # Check columns match expected
    expected_columns = pipeline.named_steps['preprocessor'].feature_names_in_
    missing_cols = set(expected_columns) - set(X_new.columns)
    extra_cols = set(X_new.columns) - set(expected_columns)
    if missing_cols or extra_cols:
        raise ValueError(f"Column mismatch: missing columns {missing_cols}, extra columns {extra_cols}")

    X_new_transformed = pipeline.transform(X_new)
    # Convert to dense if sparse
    if hasattr(X_new_transformed, 'toarray'):
        X_new_transformed = X_new_transformed.toarray()

    # Optionally create DataFrame for inspection
    preprocessor = pipeline.named_steps['preprocessor']
    num_names = preprocessor.transformers_[0][2] if hasattr(preprocessor.transformers_[0][2], '__iter__') else []
    cat_names = preprocessor.named_transformers_['cat'].get_feature_names_out(preprocessor.transformers_[1][2])
    feature_names = list(num_names) + list(cat_names)
    
    # Uncomment below to inspect transformed features
    # X_new_df = pd.DataFrame(X_new_transformed, columns=feature_names)

    # Load selector and model
    selector_model_id = selector_name + '-' + model_name  # expects format: selector-model (e.g., relieff-LogisticRegression)
    resultfolder = os.path.join(resultfolder, 'models', selector_model_id)
    selector_path = os.path.join(resultfolder, 'feature_selector.joblib')
    model_path = os.path.join(resultfolder, 'model.joblib')
    selector = joblib.load(selector_path)
    model = joblib.load(model_path)

    # Apply selector to transformed features
    X_selected = selector.transform(X_new_transformed)

    # Predict
    if hasattr(model, 'predict_proba'):
        preds = model.predict_proba(X_selected)[:, 1]
    else:
        preds = model.predict(X_selected)

    # Output predictions
    output_path = os.path.join(resultfolder, 'predictions', f'{selector_model_id}_predictions.csv')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pd.DataFrame({'prediction': preds}).to_csv(output_path, index=False)
    print(f'Predictions saved to {output_path}')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference with trained model on new data.")
    parser.add_argument('--data_path', type=str, required=True, help='Path to new data CSV')
    parser.add_argument('--feature_preprocessor', type=str, required=True, help='Path to feature preprocessor pipeline joblib')
    parser.add_argument('--model_name', type=str, required=True, help='Model name (e.g., LogisticRegression)')
    parser.add_argument('--selector_name', type=str, required=True, help='Feature selector name (e.g., relieff)')
    parser.add_argument('--resultfolder', type=str, required=True, help='Folder to save the results')
    args = parser.parse_args()
    main(args.data_path, args.feature_preprocessor, args.model_name, args.selector_name, args.resultfolder)
