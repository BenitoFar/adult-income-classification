# Adult Income Classification Project

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🎯 Project Overview

A comprehensive machine learning project for predicting income levels based on census data from the UCI Machine Learning Repository's Adult Income dataset. This project demonstrates end-to-end ML workflow including exploratory data analysis, feature engineering, model training with hyperparameter optimization, experiment tracking, and production-ready API deployment.

**Key Highlights:**
- 🔍 Comprehensive exploratory data analysis with visualizations
- 🧪 Multiple feature selection techniques (PCA, RFE, Lasso, SelectKBest)
- 🤖 Six different classifiers with hyperparameter tuning
- 📊 MLflow integration for experiment tracking
- 🚀 FastAPI-based inference service
- 📈 SHAP values for model interpretability
- 📚 Full documentation with MkDocs
- ✅ PEP8 compliant with code quality checks

## 📊 Dataset

**Source:** [UCI Machine Learning Repository - Adult Income Dataset](https://archive.ics.uci.edu/ml/datasets/adult)

**Description:** The Adult Income dataset contains census data for predicting whether an individual's income exceeds $50K/year based on demographic and employment features.

**Features:**
- Age, workclass, education, marital status, occupation, relationship, race, sex
- Capital gain/loss, hours per week, native country
- Target: Income (<=50K or >50K)

## 🏗️ Project Structure

```
├── data/                    # Raw and processed datasets
│   ├── adult/              # Original UCI dataset files
│   └── processed/          # Cleaned and feature-engineered data
├── notebooks/              # Jupyter notebooks for analysis
│   ├── 01_adult_income_classification.ipynb
│   ├── 02_mlflow_experiment_leaderboard.ipynb
│   └── 03_analyze_results.ipynb
├── src/                    # Source code
│   ├── data/              # Data loading utilities
│   ├── dataset/           # Dataset creation scripts
│   ├── features/          # Feature engineering
│   ├── models/            # Model definitions
│   ├── utils/             # Utility functions
│   ├── train_model.py     # Model training script
│   ├── compare_experiments.py  # Experiment comparison
│   ├── inference.py       # Batch inference
│   ├── inference_api.py   # FastAPI service
│   └── config.yaml        # Configuration file
├── results/               # Model outputs and metrics
│   ├── models/           # Trained models and artifacts
│   └── plots/            # Visualizations
├── reports/              # HTML reports
├── docs/                 # MkDocs documentation
├── tests/                # Unit and integration tests
├── requirements.txt      # Python dependencies
└── pyproject.toml        # Poetry configuration

```

## 🚀 Quick Start

## 🚀 Quick Start

### Prerequisites

- Python 3.11 or higher
- pip or Poetry package manager

## Installation

### Installation

**Option 1: Using pip**

```sh
# Clone the repository
git clone https://github.com/yourusername/adult-income-classification.git
cd adult-income-classification

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**Option 2: Using Poetry**

```sh
# Clone the repository
git clone https://github.com/yourusername/adult-income-classification.git
cd adult-income-classification

# Install dependencies with Poetry
poetry install

# Activate the environment
poetry shell
```

## 📖 Usage

## 📖 Usage

### Complete Workflow

**Step 1: Download Dataset**

Download the Adult dataset from the [UCI Repository](https://archive.ics.uci.edu/ml/datasets/adult) and place all files (`adult.data`, `adult.test`, `adult.names`) in the `data/adult/` directory.

**Step 2: Create Train/Test Split**

```sh
python src/dataset/make_dataset.py
```

This creates `train.csv` and `test.csv` in `data/processed/`.

**Step 3: Feature Engineering**

```sh
python src/features/build_features.py
```

This performs:
- Data cleaning (removes missing values)
- Feature scaling (numeric features)
- One-hot encoding (categorical features)

Outputs: `train_features.csv` and `test_features.csv` in `data/processed/`.

**Step 4: Model Training**

```sh
python src/train_model.py --config src/config.yaml
```

This trains multiple models with different feature selectors:
- Feature selectors: PCA, RFE, Lasso, SelectKBest
- Models: Logistic Regression, Random Forest, Gradient Boosting, XGBoost, SVM, MLP
- Performs hyperparameter tuning with RandomizedSearchCV
- Saves models, metrics, and artifacts to `results/models/`
- Logs experiments to MLflow

**Step 5: Compare Experiments**

View MLflow UI:
```sh
mlflow ui --backend-store-uri src/mlruns
```

Or generate leaderboard:
```sh
python src/compare_experiments.py
```

**Step 6: Run Inference API**

```sh
uvicorn src.inference_api:app --reload
```

Access the API documentation at `http://localhost:8000/docs`

### 🔬 Exploratory Data Analysis

Open and run the Jupyter notebooks in order:

```sh
jupyter notebook notebooks/01_adult_income_classification.ipynb
```

The notebooks include:
- Data loading and inspection
- Distribution analysis
- Correlation studies
- Visualizations
- Feature importance analysis

## 🎯 Model Performance

The project evaluates 30 model combinations (6 models × 5 feature selectors) using 5-fold cross-validation.

**Evaluation Metrics:**
- Accuracy
- F1 Score
- ROC-AUC
- Precision-Recall curves

**Best Performing Models:**
Results are tracked in MLflow and exported to `results/mlflow_leaderboard.csv`

## 🔌 API Usage

### Prediction Endpoint

**POST** `/predict`

```python
import requests

data = {
    "age": 39,
    "workclass": "State-gov",
    "fnlwgt": 77516,
    "education": "Bachelors",
    "education-num": 13,
    "marital-status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital-gain": 2174,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States"
}

response = requests.post("http://localhost:8000/predict", json=data)
print(response.json())
```

**Response:**
```json
{
    "prediction": "<=50K",
    "probability": {"<=50K": 0.78, ">50K": 0.22}
}
```

## 🧪 Testing

Run unit tests:
```sh
pytest tests/
```

## 📊 Experiment Tracking

The project uses **MLflow** for comprehensive experiment tracking:
- Hyperparameters for each run
- Performance metrics (accuracy, F1, ROC-AUC)
- Model artifacts
- Feature selection results
- SHAP visualizations

View experiments:
```sh
mlflow ui --backend-store-uri src/mlruns
```

## 📚 Documentation

Full documentation is available via MkDocs:

```sh
mkdocs serve
```

Visit `http://localhost:8000` to browse the documentation.

## 🛠️ Code Quality

This project follows Python best practices:

- **PEP8 compliance**: Enforced with `flake8`
- **Type hints**: Checked with `mypy`
- **Import optimization**: Managed with `isort`
- **Complexity analysis**: Monitored with `radon`

Run quality checks:
```sh
# Style checking
flake8 src/

# Type checking
mypy src/

# Import sorting
isort src/

# Complexity analysis
radon cc src/ -a
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Benito Farina**
- Email: benitofarina5@gmail.com
- GitHub: [@yourusername](https://github.com/yourusername)

## 🙏 Acknowledgments

- UCI Machine Learning Repository for the Adult Income dataset
- The open-source community for the amazing ML libraries used in this project

## 📈 Project Statistics

- **30 model combinations** evaluated
- **5-fold cross-validation** for robust evaluation
- **150+ hyperparameter configurations** tested
- **Full experiment tracking** with MLflow
- **Production-ready API** with FastAPI
- **Comprehensive documentation** with MkDocs
