from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# -------------------- App setup --------------------
st.set_page_config(page_title="Customer Churn Analysis", page_icon="📊", layout="wide")
st.title("📊 Customer Churn Prediction & Dashboard")
st.caption("Beginner-friendly machine learning project | Python • Pandas • Scikit-learn • Streamlit")

DATA_PATH = Path(__file__).parent / "data" / "Customer Churn.csv"


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    # Convert TotalCharges to numeric; blank values become NaN.
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    # Exclude customer ID because it does not provide useful predictive information.
    data = data.drop(columns=["customerID"], errors="ignore")
    # Remove zero-tenure rows, as they have no completed customer tenure.
    data = data[data["tenure"] > 0].copy()
    return data


@st.cache_resource
def train_model():
    data = load_data()
    X = data.drop(columns=["Churn"])
    y = data["Churn"].map({"No": 0, "Yes": 1})

    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "bool"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "confusion": confusion_matrix(y_test, predictions),
        "report": classification_report(
            y_test, predictions, target_names=["No Churn", "Churn"], output_dict=True
        ),
    }
    return model, metrics


data = load_data()
model, metrics = train_model()

# -------------------- Sidebar --------------------
with st.sidebar:
    st.header("Project information")
    st.write("**Dataset:** Telco Customer Churn")
    st.write(f"**Records used:** {len(data):,}")
    st.write("**Model:** Logistic Regression")
    st.write("**Target:** Churn (Yes / No)")
    st.divider()
    st.caption("This project uses customer charges as revenue-related indicators. The supplied dataset does not contain separate transaction or product-sales records.")

# -------------------- Tabs --------------------
tab1, tab2, tab3 = st.tabs(["📈 Dashboard & EDA", "🤖 Model Performance", "🔮 Predict Customer Churn"])

with tab1:
    st.subheader("Customer overview")
    total_customers = len(data)
    churned = int((data["Churn"] == "Yes").sum())
    retained = total_customers - churned
    churn_rate = churned / total_customers * 100
    avg_monthly = data["MonthlyCharges"].mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total customers", f"{total_customers:,}")
    c2.metric("Customers churned", f"{churned:,}")
    c3.metric("Churn rate", f"{churn_rate:.1f}%")
    c4.metric("Average monthly charge", f"${avg_monthly:.2f}")

    left, right = st.columns(2)
    with left:
        churn_counts = data["Churn"].value_counts().rename_axis("Churn").reset_index(name="Customers")
        fig = px.pie(churn_counts, names="Churn", values="Customers", hole=0.45,
                     title="Customer churn distribution")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        contract_churn = (
            data.groupby(["Contract", "Churn"]).size().reset_index(name="Customers")
        )
        fig = px.bar(contract_churn, x="Contract", y="Customers", color="Churn",
                     barmode="group", title="Churn by contract type")
        st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        fig = px.histogram(data, x="tenure", color="Churn", nbins=30,
                           title="Customer tenure distribution")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.box(data, x="Churn", y="MonthlyCharges", color="Churn",
                     title="Monthly charges by churn status")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Customer data preview")
    st.dataframe(data.head(20), use_container_width=True)

    st.subheader("Quick observations")
    st.markdown(
        f"""
        - **{churn_rate:.1f}%** of the customers in this dataset have churned.
        - Average monthly charge is **${avg_monthly:.2f}**.
        - The contract chart helps compare churn counts across contract types.
        - The tenure and monthly-charge charts help explore patterns associated with churn.
        """
    )

with tab2:
    st.subheader("Logistic Regression results")
    st.write("The data is split into 80% training and 20% testing data. Preprocessing is fitted inside a pipeline to avoid using test data during training.")

    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
    b.metric("Precision", f"{metrics['precision']*100:.1f}%")
    c.metric("Recall", f"{metrics['recall']*100:.1f}%")
    d.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")

    cm = metrics["confusion"]
    cm_df = pd.DataFrame(cm, index=["Actual No Churn", "Actual Churn"],
                         columns=["Predicted No Churn", "Predicted Churn"])
    st.write("**Confusion matrix**")
    st.dataframe(cm_df, use_container_width=True)

    report = pd.DataFrame(metrics["report"]).transpose()
    st.write("**Classification report**")
    st.dataframe(report.round(3), use_container_width=True)

    st.info("Accuracy alone may not tell the full story when churn and non-churn classes are imbalanced. Review precision, recall and ROC-AUC as well.")

with tab3:
    st.subheader("Try a customer profile")
    st.write("Change the values below and click Predict. This is a demonstration using the trained model.")

    with st.form("customer_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior citizen", ["No", "Yes"])
            partner = st.selectbox("Has partner", ["No", "Yes"])
            dependents = st.selectbox("Has dependents", ["No", "Yes"])
            tenure = st.slider("Tenure (months)", 1, 72, 12)
            phone = st.selectbox("Phone service", ["Yes", "No"])
        with col2:
            multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
            backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
            protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
            support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
        with col3:
            tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            payment = st.selectbox("Payment method", [
                "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            monthly = st.number_input("Monthly charges ($)", min_value=0.0, max_value=200.0, value=70.0)
        submitted = st.form_submit_button("Predict churn", type="primary")

    if submitted:
        profile = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": monthly * tenure,
        }])
        probability = float(model.predict_proba(profile)[0, 1])
        prediction = "Likely to churn" if probability >= 0.5 else "Likely to stay"
        st.markdown(f"### Result: {prediction}")
        st.metric("Estimated churn probability", f"{probability*100:.1f}%")
        st.progress(probability)
        st.caption("This is a model estimate, not a guarantee. Use it as a decision-support signal, not as a certainty.")
