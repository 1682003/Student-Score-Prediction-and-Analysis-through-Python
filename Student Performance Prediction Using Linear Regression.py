import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import numpy as np

# Sample data
data = {
    'hours': [1, 2, 3, 4],
    'testscore': [45, 55, 65, 71]
}

df = pd.DataFrame(data)   # If using file, replace with: pd.read_csv("filename.csv")
X = df[['hours']]
y = df[['testscore']]

# Train model
model = LinearRegression().fit(X, y)

# Predict on training data
y_pred = model.predict(X)

# Calculate errors
mae = mean_absolute_error(y, y_pred)
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y, y_pred)

# Print metrics
print("Mean Absolute Error (MAE):", round(mae, 2))
print("Mean Squared Error (MSE):", round(mse, 2))
print("Root Mean Squared Error (RMSE):", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# Histogram of test scores
plt.figure(figsize=(10, 6))
plt.hist(df["testscore"], bins=10, color="skyblue", edgecolor="black")
plt.title("Distribution of Test Scores")
plt.xlabel("Test Score")
plt.ylabel("Number of Students")
plt.grid(True)
plt.show()

# Scatter plot of actual vs predicted
plt.figure(figsize=(10, 6))
plt.scatter(X, y, color="skyblue", label="Actual Score")
plt.plot(X, y_pred, color="red", label="Predicted Regression Line")
plt.title("Model Prediction vs Actual Score")
plt.xlabel("Study Hours")
plt.ylabel("Test Score")
plt.legend()
plt.grid(True)
plt.show()



