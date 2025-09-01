import streamlit as st
import joblib
import pandas as pd

# Load the trained model
model = joblib.load('linear_regression_model.sav')

st.title('Bank Customer Churn Prediction')

st.write("""
Enter the customer details below to predict the churn probability.
""")

# Create input fields for features
credit_score = st.number_input('Credit Score', min_value=0, max_value=1000, value=600)
country = st.selectbox('Country', ['France', 'Germany', 'Spain'])
gender = st.selectbox('Gender', ['Female', 'Male'])
age = st.number_input('Age', min_value=18, max_value=100, value=40)
tenure = st.number_input('Tenure (years)', min_value=0, max_value=10, value=5)
balance = st.number_input('Balance', min_value=0.0, value=50000.0)
products_number = st.number_input('Number of Products', min_value=1, max_value=4, value=1)
credit_card = st.selectbox('Has Credit Card', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
active_member = st.selectbox('Is Active Member', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
estimated_salary = st.number_input('Estimated Salary', min_value=0.0, value=50000.0)

# Prediction button
if st.button('Predict Churn'):
    # Create a DataFrame from input values
    input_data = pd.DataFrame([[credit_score, country, gender, age, tenure, balance, products_number, credit_card, active_member, estimated_salary]],
                              columns=['credit_score', 'country', 'gender', 'age', 'tenure', 'balance', 'products_number', 'credit_card', 'active_member', 'estimated_salary'])

    # Apply one-hot encoding to match the training data
    input_data = pd.get_dummies(input_data, columns=['country', 'gender'])

    # Ensure all columns from training data are present and in the correct order
    # This is crucial because get_dummies might not create columns for all categories if they are not in the input
    # We need to manually add missing columns with a value of 0
    train_cols = ['credit_score', 'age', 'tenure', 'balance', 'products_number', 'credit_card', 'active_member', 'estimated_salary', 'country_France', 'country_Germany', 'country_Spain', 'gender_Female', 'gender_Male']
    for col in train_cols:
        if col not in input_data.columns:
            input_data[col] = 0

    # Reorder columns to match the training data order
    input_data = input_data[train_cols]


    # Make prediction
    prediction = model.predict(input_data)

    # Display the prediction
    st.subheader('Prediction Result:')
    # Linear regression output is continuous, interpret as probability or score
    st.write(f"Predicted churn score: {prediction[0]:.4f}")
    st.write("Note: This is a score from a linear regression model. A higher score suggests a higher likelihood of churn.")
