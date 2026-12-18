import streamlit as st
import pandas as pd
import joblib
import numpy as np
data = joblib.load("models/best_model.pkl")
model = data["model"]
scaler = data["scaler"]
features = data["features"]
model_name = data["name"]
st.set_page_config(page_title="Software Defect Prediction",layout="wide")
st.title("Software Defect Prediction System")
st.divider()
def prepare_data(input_df):
    input_df = input_df[features].copy()
    if scaler is not None:
        input_df = scaler.transform(input_df)
    return input_df
def make_predictions(input_df):
    processed_data = prepare_data(input_df)
    predictions = model.predict(processed_data)
    probabilities = model.predict_proba(processed_data)[:, 1]
    return predictions, probabilities
st.header("1. Manual Software Defect Prediction")
input_data = {}
with st.form("prediction_form"):
    for i, feature in enumerate(features):
        input_data[feature] = st.number_input(
            feature,
            min_value=0.0,
            value=0.0,
            step=1.0,
            format="%.4f",
            key="manual_" + feature
        )
    submit = st.form_submit_button(
        "Predict Defect",
        use_container_width=True
    )

if submit:
    input_df = pd.DataFrame(
        [input_data],
        columns=features
    )

    try:
        # Check that inputs are valid
        if input_df.isnull().any().any():
            st.error("Please enter valid numerical values.")
        elif not np.isfinite(input_df.to_numpy()).all():
            st.error("Please enter finite numerical values.")
        else:
            predictions, probabilities = make_predictions(input_df)
            prediction = predictions[0]
            probability = probabilities[0]
            st.subheader("Manual Prediction Result")
            col1, col2 = st.columns(2)
            with col1:
                if prediction == 1:
                    st.error("Potentially Defective Module")
                else:
                    st.success("Predicted Non-defective Module")
            with col2:
                st.metric(
                    "Defect Probability",
                    f"{probability * 100:.2f}%"
                )
    except Exception as e:
        st.error("Prediction error: " + str(e))
st.divider()
st.header("2. Batch Software Defect Prediction")
uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"],
    key="batch_file"
)

if uploaded_file is not None:
    try:
        batch_df = pd.read_csv(uploaded_file)
        if batch_df.empty:
            st.error("The uploaded CSV file is empty.")
        else:
            st.subheader("Uploaded Dataset")
            st.dataframe(
                batch_df.head(),
                use_container_width=True
            )
            missing_features = [
                feature for feature in features
                if feature not in batch_df.columns
            ]
            if missing_features:
                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_features)
                )
            else:
                input_df = batch_df[features].apply(
                    pd.to_numeric,
                    errors="coerce"
                )
                if input_df.isnull().any().any():
                    st.error(
                        "The CSV contains missing or non-numeric values."
                    )
                elif not np.isfinite(input_df.to_numpy()).all():
                    st.error(
                        "The CSV contains infinite values."
                    )
                elif st.button(
                    "Predict All Modules",
                    use_container_width=True
                ):
                    predictions, probabilities = make_predictions(
                        input_df
                    )
                    results_df = batch_df.copy()
                    results_df["Predicted_Defect"] = predictions
                    results_df["Defect_Probability"] = (
                        probabilities * 100
                    ).round(2)
                    results_df["Prediction_Result"] = [
                        "Defective" if p == 1
                        else "Non-defective"
                        for p in predictions
                    ]
                    st.subheader("Batch Prediction Results")
                    st.dataframe(
                        results_df,
                        use_container_width=True
                    )
                    total_modules = len(results_df)
                    defective = int((predictions == 1).sum())
                    non_defective = int((predictions == 0).sum())
                    st.subheader("Prediction Summary")
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Total Modules",total_modules)
                    col2.metric("Defective Modules",defective)
                    col3.metric("Non-defective Modules",non_defective)
    except Exception as e:
        st.error("Error processing CSV file: " + str(e))
