# Inference API Documentation

This document describes the FastAPI-based inference API for serving trained models.

## Overview

- The API loads the trained model and feature selector from the output folder specified in the config
- Exposes `/predict` endpoint for batch or single predictions
- Interactive documentation available at `/docs`

## Endpoints


### `POST /predict`

- **Request Body:**
    - JSON object with feature values matching the training schema
    - Supports batch prediction (list of records)

- **Response:**
    - Predicted class/label
    - Probability/confidence scores (if supported)


### `GET /docs`

- Interactive Swagger UI for API exploration

## Usage Example

```bash
uvicorn src.inference_api:app --reload
```

Send a prediction request:

```bash
curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d '{"feature1": value1, "feature2": value2, ...}'
```

## Error Handling

- Returns clear error messages for missing/invalid features
- Validates input using Pydantic schemas

## Extending the API

- Add new endpoints for model info, health checks, or batch uploads as needed

---
See README and usage guide for more details.
