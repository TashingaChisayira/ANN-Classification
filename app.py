import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping, TensorBoard
import pandas as pd
import numpy as np
import pickle

#load the model
model = load_model("model.h5")

#load encoders and scaler

with open('label_encoder_gender.pkl', 'rb') as file:
    label_encoder_gender = pickle.load(file)

with open('one_hot_encoded_geography.pkl', 'rb') as file:
    one_hot_encoded_geography = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler  = pickle.load(file)

#Streamlit Application
st.title("ANN Churn Classification Model")


geography = st.selectbox('Geography', options=one_hot_encoded_geography.categories_[0])
gender = st.selectbox('Gender', options=label_encoder_gender.classes_)
age = st.slider('Age', 18, 99)
balance = st.number_input('Balance')
credit_score = st.number_input('CreditScore')
estimated_salary = st.number_input('Estimated Salary')
tenure = st.slider('Tenure', 0, 10)
num_of_products = st.slider('NumOfProducts', 1,4)
has_cr_card = st.selectbox('Has Credit Card', options=[0, 1])
is_active_member = st.selectbox('Is Active Member', [0,1])

#Prepare the input data
input = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender' : [label_encoder_gender.transform([gender])[0]],
    'Age' : [age],
    'Tenure' : [tenure],
    'Balance' : [balance],
    'NumOfProducts' : [num_of_products],
    'HasCrCard' : [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary' : [estimated_salary]
})

#Get the geography 
geo = one_hot_encoded_geography.transform([[geography]]).toarray()
feat_names = one_hot_encoded_geography.get_feature_names_out(['Geography'])

#Combine geography dataframes
geography_df = pd.DataFrame(geo, columns= feat_names)

#Combine the dataframes
input_data = pd.concat([input.reset_index(drop=True), geography_df], axis=1)

#Scale the data
input_scaled = scaler.transform(input_data)

#Scale the data
prediction = model.predict(input_scaled)
prediction_probab = prediction[0][0]

#Write the output
st.write(f"Prediction probability is: {prediction_probab:.2f}")

if prediction_probab >= 0.5:
    st.write("The customer is likely to churn.")
else:
    st.write("The customer is not likely to churn.")