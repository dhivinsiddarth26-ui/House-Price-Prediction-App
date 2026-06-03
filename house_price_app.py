import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Title
st.title("House Price Prediction App")

# Dataset
data = {
    "area": [500, 800, 1000, 1200, 1500, 1800, 2000],
    "bedrooms": [1, 2, 2, 3, 3, 4, 4],
    "price": [1000000, 1500000, 2000000, 2400000, 3000000, 3500000, 4000000]
}

df = pd.DataFrame(data)

# Features & target
X = df[["area", "bedrooms"]]
y = df["price"]

# Train model
model = LinearRegression()
model.fit(X, y)
y_pred = model.predict(X)

mae = mean_absolute_error(y, y_pred)
mse = mean_squared_error(y, y_pred)

st.write("MAE:", mae)
st.write("MSE:", mse)

# User input
area = st.number_input("Enter area (sqft):")
bedrooms = st.number_input("Enter bedrooms:")

# Predict
if st.button("Predict"):
    prediction = model.predict([[area, bedrooms]])
    st.success(f"Predicted Price: ₹{int(prediction[0])}")