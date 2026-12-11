import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, roc_auc_score
)
from src.data_loader import load_heart_data
from src.ml_pipeline import build_model

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="wide")

st.title("❤️ Heart Disease Prediction")
st.caption("Week 4 • Machine Learning & AI Capstone Project")
st.warning(
    "Educational demonstration only. This model is not a medical device and must not "
    "be used to diagnose, treat, or make decisions about anyone's health."
)

@st.cache_data
def get_data():
    return load_heart_data()

@st.cache_resource
def get_experiment():
    data = get_data()
    X = data.drop(columns=["target"])
    y = data["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test

try:
    data = get_data()
    X_train, X_test, y_train, y_test = get_experiment()
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.info("Check your internet connection. The first run downloads the Cleveland Heart Disease dataset.")
    st.stop()

st.subheader("Dataset overview")
c1, c2, c3 = st.columns(3)
c1.metric("Records", f"{len(data)}")
c2.metric("Input features", f"{data.shape[1] - 1}")
c3.metric("Positive target records", f"{int(data.target.sum())}")
with st.expander("Preview dataset"):
    st.dataframe(data.head(10), use_container_width=True)
with st.expander("About the dataset and target"):
    st.write(
        "This project uses the Cleveland subset of the UCI Heart Disease dataset. "
        "The original target values 1–4 are grouped as 1 (disease present); 0 means "
        "the original target was 0 (disease absent). Missing values are handled "
        "inside the preprocessing pipeline."
    )

st.divider()
st.subheader("Train and evaluate a model")
model_name = st.selectbox("Choose an algorithm", ["Logistic Regression", "Decision Tree"])
model = build_model(model_name)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)
auc = roc_auc_score(y_test, probabilities)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Accuracy", f"{accuracy:.3f}")
m2.metric("Precision", f"{precision:.3f}")
m3.metric("Recall", f"{recall:.3f}")
m4.metric("F1-score", f"{f1:.3f}")
m5.metric("ROC-AUC", f"{auc:.3f}")

left, right = st.columns(2)
with left:
    st.markdown("#### Confusion matrix")
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, display_labels=["No disease", "Disease"], ax=ax, cmap="Blues"
    )
    ax.set_title("Confusion Matrix")
    st.pyplot(fig)
    plt.close(fig)
with right:
    st.markdown("#### ROC curve")
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"{model_name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

st.divider()
st.subheader("Try a sample prediction")
st.write("Enter example feature values to see the model output. Use this only to understand the software workflow.")
# Keep the form inputs aligned with the original Cleveland dataset feature definitions.
with st.form("prediction_form"):
    a, b, c = st.columns(3)
    with a:
        age = st.number_input("Age (years)", 18, 100, 55)
        sex = st.selectbox("Sex (dataset code)", [0, 1], index=1, help="Dataset coding: 0 or 1.")
        cp = st.selectbox("Chest pain type (0–3)", [0, 1, 2, 3], index=0)
        trestbps = st.number_input("Resting blood pressure", 80.0, 250.0, 130.0)
        chol = st.number_input("Serum cholesterol", 100.0, 600.0, 240.0)
    with b:
        fbs = st.selectbox("Fasting blood sugar > 120 mg/dl", [0, 1])
        restecg = st.selectbox("Resting ECG (0–2)", [0, 1, 2])
        thalach = st.number_input("Maximum heart rate achieved", 60.0, 250.0, 150.0)
        exang = st.selectbox("Exercise-induced angina", [0, 1])
    with c:
        oldpeak = st.number_input("ST depression", 0.0, 10.0, 1.0, step=0.1)
        slope = st.selectbox("Slope of peak exercise ST segment (0–2)", [0, 1, 2])
        ca = st.selectbox("Number of major vessels (0–3)", [0, 1, 2, 3])
        thal = st.selectbox("Thal (dataset code)", [0, 1, 2, 3], index=2)
    submitted = st.form_submit_button("Run demonstration prediction")

if submitted:
    sample = pd.DataFrame([{
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal
    }])
    result = int(model.predict(sample)[0])
    probability = float(model.predict_proba(sample)[0, 1])
    st.info(
        f"Model output: {'Positive class (dataset target 1)' if result else 'Negative class (dataset target 0)'} "
        f"— estimated model probability for positive class: {probability:.1%}."
    )
    st.caption("This is a model output, not an estimate of your actual medical risk.")

st.caption("Dataset: UCI Machine Learning Repository — Heart Disease (Cleveland subset).")
