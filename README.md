# Customer Churn Prediction

An end-to-end machine learning project that predicts whether a telecom customer is likely to churn. The project covers data acquisition, preprocessing, exploratory data analysis, model training, evaluation, model persistence, and an interactive Streamlit prediction dashboard.

## Project Overview

Customer churn is a classification problem where the objective is to identify customers who are likely to leave a service. This project uses the publicly available IBM Telco Customer Churn dataset.

### Workflow

1. Load the Telco Customer Churn dataset.
2. Clean missing and inconsistent values.
3. Perform exploratory data analysis.
4. Split the data into training and test sets.
5. Preprocess numerical and categorical features with a scikit-learn pipeline.
6. Train Logistic Regression and Random Forest models.
7. Compare accuracy, precision, recall, F1-score and ROC-AUC.
8. Save the better model as a reusable pipeline.
9. Use the Streamlit app to make individual churn predictions.

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Jupyter Notebook

## Dataset

The project uses the IBM Telco Customer Churn dataset. The dataset contains customer demographic information, subscribed services, contract/account information and the `Churn` target.

The training script downloads the public CSV automatically if it is not present locally.

Source used by the project:
https://github.com/treselle-systems/customer_churn_analysis/blob/master/WA_Fn-UseC_-Telco-Customer-Churn.csv

## Project Structure

```text
customer-churn-prediction/
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
│
├── data/
│   └── .gitkeep
│
├── models/
│   └── .gitkeep
│
├── reports/
│   └── .gitkeep
│
├── src/
│   ├── __init__.py
│   └── model_utils.py
│
└── notebooks/
    └── customer_churn_analysis.ipynb
```

## Installation

```bash
git clone <your-repository-url>
cd customer-churn-prediction

python -m venv .venv
```

### Windows

```bash
.venv\Scripts\activate
```

### macOS/Linux

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train the Models

```bash
python train.py
```

The script will:

- Download the dataset if necessary
- Clean and preprocess the data
- Train Logistic Regression
- Train Random Forest
- Compare model performance
- Save the best model to `models/churn_pipeline.joblib`
- Save evaluation results to `reports/metrics.json`
- Save a confusion matrix and feature-importance/coefficients plot to `reports/`

## Run the Streamlit Application

After training:

```bash
streamlit run app.py
```

The application provides:

- Dataset overview
- Churn distribution
- Model evaluation metrics
- Interactive customer prediction
- Churn probability
- Basic retention-oriented interpretation

## Important Note

This repository is an educational portfolio project. Do not claim specific internship responsibilities, technologies, model scores, or business results unless you actually performed or verified them.

