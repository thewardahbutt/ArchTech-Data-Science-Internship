import yfinance as yf
import pandas as pd

# Download Apple's historical stock data
stock = yf.download("AAPL", period="5y", auto_adjust=False, progress=False, threads=False)

# Display the first five rows
print("FIRST FIVE ROWS:")
print(stock.head())

# Display dataset information
print("\nDATASET SHAPE:")
print(stock.shape)

print("\nDATASET COLUMNS:")
print(stock.columns)
# Prepare data for prediction

# Handle column format from Yahoo Finance
if isinstance(stock.columns, pd.MultiIndex):
    stock.columns = stock.columns.get_level_values(0)

# Reset index
stock = stock.reset_index()

# Use previous day's closing price to predict today's closing price
stock["Previous_Close"] = stock["Close"].shift(1)

# Remove missing values
data = stock[[stock.columns[0], "Previous_Close", "Close"]].dropna()
data.rename(columns={data.columns[0]: "Date"}, inplace=True)

print("\nPREPARED DATA:")
print(data.head())

print("\nMISSING VALUES:")
print(data.isnull().sum())
data = stock[[stock.columns[0], "Previous_Close", "Close"]].dropna()
data.rename(columns={data.columns[0]: "Date"}, inplace=True)
# Train Linear Regression Model

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Select features and target
X = data[["Previous_Close"]]
y = data["Close"]

# Split data chronologically (80% training, 20% testing)
split = int(len(data) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate the model
print("\nMODEL EVALUATION:")
print("Mean Absolute Error:", mean_absolute_error(y_test, predictions))
print("Root Mean Squared Error:", np.sqrt(mean_squared_error(y_test, predictions)))
print("R2 Score:", r2_score(y_test, predictions))
# Visualize Actual vs Predicted Stock Prices

import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))

plt.plot(y_test.values, label="Actual Prices")
plt.plot(predictions, label="Predicted Prices")

plt.title("Apple Stock Price Prediction")
plt.xlabel("Test Data")
plt.ylabel("Stock Price (USD)")

plt.legend()
plt.tight_layout()

plt.savefig("stock_prediction_graph.png")
plt.show()
# Save the trained model

import joblib

joblib.dump(model, "stock_price_model.pkl")

print("\nSTOCK MODEL SAVED SUCCESSFULLY!")# Save the trained model

import joblib

joblib.dump(model, "stock_price_model.pkl")

print("\nSTOCK MODEL SAVED SUCCESSFULLY!")
