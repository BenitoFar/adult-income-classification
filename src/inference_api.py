"""
FastAPI Inference API for Adult Income Prediction.
Loads trained model and feature selector, exposes /predict endpoint for inference.

Main workflow:
1. Loads trained feature selector and model from output directory at startup.
2. Defines `/predict` endpoint for single/batch predictions using Pydantic schema.
3. Validates input, applies feature selection, and returns predictions and probabilities.
4. Handles errors gracefully and returns informative messages.
5. `/docs` endpoint provides interactive API documentation.
"""


from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import os
import pandas as pd

app = FastAPI(title="Adult Income Prediction Inference API", description="API for model inference using trained model and feature selector.\n\nUsage Example:\n\nPOST /predict\n{\n  \"data\": {\n    \"age\": 37,\n    \"workclass\": \"Private\",\n    ...\n  }\n}\n\nSee /docs for interactive testing.")

# Output directory for model and selector

output_dir = os.environ.get("MODEL_OUTPUT_DIR", "results/models/pca-LogisticRegression")
model = None
feature_selector = None
feature_pipeline = None
model_path = None
selector_path = None
pipeline_path = os.path.join(os.path.dirname(output_dir), "..", "..", "data", "processed", "feature_pipeline.joblib")


# Load model, selector, and pipeline at startup
@app.on_event("startup")
def load_model_and_selector():
    global model, feature_selector, feature_pipeline, model_path, selector_path, pipeline_path
    selector_path = os.path.join(output_dir, "feature_selector.joblib")
    model_path = os.path.join(output_dir, "model.joblib")
    pipeline_path = os.path.join(os.path.dirname(output_dir), "..", "..", "data", "processed", "feature_pipeline.joblib")
    try:
        feature_selector = joblib.load(selector_path)
    except Exception as e:
        feature_selector = None
        print(f"Error loading feature selector: {e}")
    try:
        model = joblib.load(model_path)
    except Exception as e:
        model = None
        print(f"Error loading model: {e}")
    try:
        feature_pipeline = joblib.load(pipeline_path)
    except Exception as e:
        feature_pipeline = None
        print(f"Error loading feature pipeline: {e}")

# Custom input data model

class InputData(BaseModel):
    data: dict


@app.post("/predict")
def predict(input_data: InputData):
    """
    Predict endpoint for model inference.
    Example request:
    {
      "data": {
        "age": 37,
        "workclass": "Private",
        ...
      }
    }
    Returns:
        dict: Prediction and probability/confidence scores.
    """
    if model is None or feature_selector is None:
        raise HTTPException(status_code=500, detail="Model or selector not loaded.")
    # Convert input dict to DataFrame
    df = pd.DataFrame([input_data.data])
    # Apply feature pipeline (preprocessing)
    if feature_pipeline is None:
        raise HTTPException(status_code=500, detail="Feature pipeline not loaded.")
    try:
        X_processed = feature_pipeline.transform(df)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Feature pipeline error: {e}")
    # Apply feature selection
    try:
        X_selected = feature_selector.transform(X_processed)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Feature selection error: {e}")
    # Predict using loaded model
    try:
        pred = model.predict(X_selected)
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_selected)[:, 1].tolist()
        else:
            proba = None
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Model prediction error: {e}")
    return {
        "prediction": pred.tolist(),
        "probability": proba
    }


# Info endpoint to report loaded model/selector/pipeline and output directory
@app.get("/info")
def info():
    """
    Returns info about loaded model, selector, pipeline, and output directory.
    """
    return {
        "output_dir": output_dir,
        "model_path": model_path,
        "selector_path": selector_path,
        "pipeline_path": pipeline_path,
        "model_loaded": model is not None,
        "selector_loaded": feature_selector is not None,
        "pipeline_loaded": feature_pipeline is not None
    }

# Custom docs endpoint (optional, FastAPI provides /docs by default)
# You can remove this if not needed; FastAPI provides /docs automatically.
# (Commented out to avoid overriding FastAPI's built-in Swagger UI)
@app.get("/docs", include_in_schema=False)
def custom_docs():
    return app.openapi()
