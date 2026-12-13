# Stock Price Prediction

Project Overview

This project uses historical Apple (AAPL) stock market data to estimate stock closing prices using a Machine Learning model.

Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn
* yfinance

Work Performed

* Collected five years of historical Apple stock data using yfinance.
* Checked and handled missing values.
* Prepared the dataset for model training.
* Created a Previous_Close feature using the previous day’s closing price.
* Split the data chronologically into 80% training and 20% testing sets.
* Trained a Linear Regression model.
* Compared actual and predicted stock prices using a graph.

Model Evaluation Results

* Mean Absolute Error (MAE): 3.4579
* Root Mean Squared Error (RMSE): 4.7757
* R-squared (R²): 0.9801

The model explained approximately 98.01% of the variation in the test data.

Project Files

The project includes the Python implementation, trained model, and prediction graph.

Learning Outcomes

This project provided practical experience in collecting financial data, preprocessing datasets, training a regression model, and evaluating its performance.

Note: This model estimates the current day’s closing price using the previous day’s closing price. It is a learning project, not a financial forecasting tool.
