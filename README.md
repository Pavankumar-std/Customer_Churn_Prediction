<<<<<<< HEAD
# Customer Churn Prediction & Dashboard

A beginner-friendly customer churn analysis and prediction project using Python, Pandas, Scikit-learn, Plotly and Streamlit.

## Dataset

The supplied `Customer Churn.csv` contains 7,043 telecom customer records and 21 columns, including customer profile, services, contract, tenure, monthly charges, total charges and the churn label.

The app converts `TotalCharges` to numeric, removes the customer ID, and excludes zero-tenure records before model training.

**Important scope note:** The supplied dataset contains customer billing fields (`MonthlyCharges` and `TotalCharges`) but no separate transaction or product-sales table. Therefore, this project shows revenue-related customer charge analysis, not actual product sales trend analysis.

## Features

- Customer overview KPIs
- Churn distribution chart
- Churn by contract chart
- Tenure and monthly-charge analysis
- Logistic Regression churn model
- Train/test split with stratification
- Preprocessing pipeline for missing values and categorical data
- Accuracy, precision, recall, ROC-AUC and confusion matrix
- Interactive customer churn prediction form

## Run in VS Code (Windows)

Open this folder in VS Code and select Terminal → New Terminal.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

Install packages:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run:

```powershell
python -m streamlit run app.py
```

Open the local URL printed in the terminal, usually `http://localhost:8501`.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository, for example `customer-churn-prediction-dashboard`.
2. Upload `app.py`, `requirements.txt`, `data/Customer Churn.csv`, `README.md` and `.gitignore`.
3. Do not upload `.venv` or `__pycache__`.
4. Go to https://share.streamlit.io/ and sign in with GitHub.
5. Create an app and select your repository.
6. Set the main file path to `app.py`.
7. Deploy. No API key or secrets are required.

## Project explanation for internship review

"My project is Customer Churn Prediction and Dashboard. I used a telecom customer dataset containing customer details, services, contract information, tenure and billing charges. I cleaned the data, converted TotalCharges into numeric format and removed the customer ID from the model features. I explored churn patterns using charts and built a Logistic Regression classification pipeline with preprocessing and an 80/20 train-test split. The dashboard displays churn KPIs, contract and tenure analysis, model evaluation metrics and an interactive form to estimate churn probability for a sample customer."

## Limitations

- This is a beginner-level machine-learning project.
- Logistic Regression estimates churn probability from patterns in the supplied dataset; it does not prove why a customer will leave.
- The dataset does not include transaction-level sales records.
- Predictions are estimates and should not be treated as guaranteed outcomes.
=======
# Customer_Churn_Prediction
>>>>>>> 079650814306470ac116c709f81bbbf181c255bf
