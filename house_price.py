import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Step 1: Create dataset (simple)
data = {
    "area": [500, 800, 1000, 1200, 1500, 1800, 2000],
    "price": [1000000, 1500000, 2000000, 2400000, 3000000, 3500000, 4000000]
}

df = pd.DataFrame(data)

# Step 2: Features & Target
X = df[["area"]]
y = df["price"]

# Step 3: Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 4: Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 5: Predict
y_pred = model.predict(X_test)

# Step 6: Evaluate
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)

# Step 7: Test prediction
new_area = [[1600]]
predicted_price = model.predict(new_area)
print("Predicted price for 1600 sqft:", predicted_price[0])