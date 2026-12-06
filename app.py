
import joblib
from pathlib import Path

import pandas as pd
import streamlit as st


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Machine Failure Prediction",
    page_icon="⚙️"
)

st.title("⚙️ Machine Failure Prediction")
st.write("Enter the machine parameters and run a prediction.")


# --------------------------------------------------
# Load trained model
# --------------------------------------------------

model_path = Path(__file__).with_name("machine_failure_model.pkl")

try:
    artifact = joblib.load(model_path)

    model = artifact["model"]
    feature_names = artifact["feature_names"]
    type_options = artifact["type_options"]
    model_name = artifact["model_name"]

except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()


if not feature_names:
    st.error("Feature names are missing.")
    st.stop()


st.caption(f"Model: {model_name}")


# --------------------------------------------------
# Input form
# --------------------------------------------------

with st.form("prediction_form"):

    st.subheader("Machine Parameters")

    inputs = {}
    columns = st.columns(2)

    for index, feature in enumerate(feature_names):

        with columns[index % 2]:

            if feature == "Type":

                inputs[feature] = st.selectbox(
                    "Machine Type",
                    options=type_options
                )

            else:

                inputs[feature] = st.number_input(
                    feature,
                    value=0.0,
                    format="%.2f"
                )

    submitted = st.form_submit_button("Predict Failure")


# --------------------------------------------------
# Prediction
# --------------------------------------------------

if submitted:

    try:

        input_data = pd.DataFrame(
            [inputs],
            columns=feature_names
        )

        # Predict failure probability
        probabilities = model.predict_proba(input_data)[0]

        # Locate positive class (machine failure = 1)
        positive_class_index = list(model.classes_).index(1)

        failure_probability = probabilities[positive_class_index]

        # Apply the threshold selected during training
        prediction = int(failure_probability >= 0.5)

        st.divider()

        st.subheader("Prediction Result")

        if prediction == 1:

            st.error("⚠️ Machine Failure Predicted")

        else:

            st.success("✅ No Machine Failure Predicted")

        st.metric(
            "Failure Probability",
            f"{failure_probability * 100:.2f}%"
        )

        st.progress(float(failure_probability))

        st.write("Class Probabilities:")

        probability_df = pd.DataFrame({
            "Class": model.classes_,
            "Probability": probabilities
        })

        st.dataframe(
            probability_df,
            hide_index=True,
            use_container_width=True
        )

    except Exception as exc:

        st.error(f"Prediction failed: {exc}")
