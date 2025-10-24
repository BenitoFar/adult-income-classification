# Usage Guide

This guide explains how to use the modular classification pipeline, train models, track experiments, compare results, and deploy the inference API.

## 1. Installation

Clone the repository:

```sh
git clone <repo-url>
cd Benito-Farina-TestDataScience-1
```

Install dependencies:

```sh
pip install -r requirements.txt
```

Or, if using Poetry:
```sh
poetry install
```

## 2. Download Data

Download the Adult dataset from the UCI repository and place all files in `data/adult/`.

## 3. Create Train/Test Split

Run:

```sh
python src/dataset/make_dataset.py
```
This creates `train.csv` and `test.csv` in `data/processed/`.

## 4. Preprocess and Feature Engineering

Run:

```sh
python src/features/build_features.py
```
This cleans the data (removes missing values), scales numeric features, and one-hot encodes categorical features. Outputs are `train_features.csv` and `test_features.csv` in `data/processed/`.

## 5. Training

Run:

```sh
python src/train_model.py --config src/config.yaml
```
Trains models, performs feature selection, saves models and metrics in `results/models/`.

## 6. Experiment Tracking & Leaderboard

MLflow UI:
```sh
mlflow ui
```
Compare experiments:
```sh
python src/compare_experiments.py
```
Leaderboard CSV is generated for easy comparison.

## 7. Inference API

## Inference API Usage

After training, you can run the FastAPI inference server:

```powershell
uvicorn src.inference_api:app --reload --port 8000
```

Access the interactive docs at [http://localhost:8000/docs](http://localhost:8000/docs).

### Example Request Payload

```json
{
	"data": {
		"age": 47,
		"workclass": "Private",
		"fnlwgt": 162034,
		"education": "Bachelors",
		"education-num": 13,
		"marital-status": "Married-civ-spouse",
		"occupation": "Sales",
		"relationship": "Husband",
		"race": "White",
		"sex": "Male",
		"capital-gain": 0,
		"capital-loss": 0,
		"hours-per-week": 70,
		"native-country": "United-States"
	}
}
```

### Example Python Client

```python
import requests

url = "http://localhost:8000/predict"
payload = {
	"data": {
		"age": 47,
		"workclass": "Private",
		"fnlwgt": 162034,
		"education": "Bachelors",
		"education-num": 13,
		"marital-status": "Married-civ-spouse",
		"occupation": "Sales",
		"relationship": "Husband",
		"race": "White",
		"sex": "Male",
		"capital-gain": 0,
		"capital-loss": 0,
		"hours-per-week": 70,
		"native-country": "United-States"
	}
}
response = requests.post(url, json=payload)
print(response.json())
```

## 8. Reproducibility

All models, selectors, and metrics are saved for reproducibility.
SHAP interpretability outputs are generated in results folders.

## 9. Troubleshooting

- Ensure all paths in config are correct
- Check MLflow tracking URI if using remote server
- Review logs and outputs in the results folder

---
For more details, see the README and API documentation.
