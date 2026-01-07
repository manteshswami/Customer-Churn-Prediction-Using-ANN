import streamlit as st
import tensorflow as tf
import pandas as pd
import pickle

# -------------------------------------------
# Load model
# -------------------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model.h5", compile=False)

model = load_model()

# -------------------------------------------
# Load encoders & scaler
# -------------------------------------------
with open("label_encoder_gender.pkl", "rb") as f:
    label_encoder_gender = pickle.load(f)

with open("onehot_encoder_geo.pkl", "rb") as f:
    onehot_encoder_geo = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# -------------------------------------------
# Streamlit UI
# -------------------------------------------
st.title("💼 Customer Churn Prediction App")
st.write("Enter customer details and click **Predict** to check churn risk.")

# Input fields
geography = st.selectbox("🌍 Geography", onehot_encoder_geo.categories_[0])
gender = st.selectbox("👤 Gender", label_encoder_gender.classes_)
age = st.slider("🎂 Age", 18, 92, 30)
credit_score = st.number_input("💳 Credit Score", 300, 850, 600)
balance = st.number_input("💰 Balance", min_value=0.0, value=50000.0)
estimated_salary = st.number_input("💵 Estimated Salary", min_value=0.0, value=50000.0)
tenure = st.slider("📆 Tenure (Years)", 0, 10, 3)
num_of_products = st.slider("🛍️ Number of Products", 1, 4, 2)
has_cr_card = st.selectbox("💳 Has Credit Card?", [0, 1])
is_active_member = st.selectbox("⚙️ Is Active Member?", [0, 1])

# -------------------------------------------
# Predict Button
# -------------------------------------------
if st.button("🔮 Predict Churn"):

    # Encode Gender
    gender_encoded = label_encoder_gender.transform([gender])[0]

    # Encode Geography
    geo_encoded = onehot_encoder_geo.transform([[geography]]).toarray()
    geo_df = pd.DataFrame(
        geo_encoded,
        columns=onehot_encoder_geo.get_feature_names_out(["Geography"])
    )

    # Create input DataFrame
    input_data = pd.DataFrame({
        "CreditScore": [credit_score],
        "Gender": [gender_encoded],
        "Age": [age],
        "Tenure": [tenure],
        "Balance": [balance],
        "NumOfProducts": [num_of_products],
        "HasCrCard": [has_cr_card],
        "IsActiveMember": [is_active_member],
        "EstimatedSalary": [estimated_salary]
    })

    # Merge with geography
    input_data = pd.concat([input_data, geo_df], axis=1)

    # Align columns with training data
    input_data = input_data.reindex(
        columns=scaler.feature_names_in_, fill_value=0
    )

    # Scale data
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)
    churn_prob = prediction[0][0]

    # Display result
    st.subheader("📊 Prediction Result")
    if churn_prob > 0.5:
        st.error(f"🚨 Customer is **Likely to Churn** (Probability: {churn_prob:.2f})")
    else:
        st.success(f"✅ Customer is **Not Likely to Churn** (Probability: {churn_prob:.2f})")

    # Optional debug
    with st.expander("🔍 Show Input Data"):
        st.dataframe(input_data)
