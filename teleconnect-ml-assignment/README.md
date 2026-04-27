# TeleConnect Customer Churn Prediction & Revenue Forecasting

This project builds an end-to-end Machine Learning pipeline to predict customer churn (classification) and forecast monthly revenue per customer (regression) for TeleConnect.

## Dataset
- **Source**: [Kaggle Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Description**: 7,043 customer records detailing service subscriptions, billing info, and demographics to identify churn risk and revenue.

## Installation & Setup
```bash
git clone https://github.com/your-username/teleconnect-ml-assignment.git
cd teleconnect-ml-assignment
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## How to Run
1. Place the dataset `WA_Fn-UseC_-Telco-Customer-Churn.csv` into `data/raw/`
2. Run notebooks sequentially:
    - `01_EDA.ipynb`
    - `02_preprocessing.ipynb` 
    - `03_classification.ipynb`
    - `04_regression.ipynb`
    - `05_interpretation.ipynb`

## Results Summary
*(To be populated post-analysis)*
- **Best Classification Model**: 
- **Best Regression Model**: 
- **Key Insight**: 

## Project Architecture
- `data/`: Raw and processed dataset files.
- `notebooks/`: Jupyter notebooks split by pipeline stage.
- `src/`: Modular Python scripts for reusable code components (loaders, models, utils).
- `models/`: Exported `.pkl` best models and preprocessors.
- `reports/`: Markdown evaluation reports and generated plot figures.
- `tests/`: Unit tests ensuring code quality.

## Tech Stack
- **Data Manipulation**: `pandas`, `numpy`
- **Machine Learning**: `scikit-learn`
- **Visualization**: `matplotlib`, `seaborn`
- **Interpretation**: `shap`
- **Environment**: `jupyter`
