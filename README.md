# Salary Prediction Using Simple Linear Regression

## Project Overview

This project demonstrates a **Simple Linear Regression model** built using Python and Scikit-Learn 
to predict employee salaries based on years of experience.

It covers the complete machine learning workflow including:
- Data loading
- Exploratory Data Analysis (EDA)
- Data preprocessing
- Model training
- Model evaluation
- Visualization
- Prediction

---

## Problem Statement

The goal is to predict employee salary based on years of experience using a machine learning model.

---

## Dataset Information

The dataset contains two columns:

- YearsExperience → Independent variable (feature)
- Salary → Dependent variable (target)

---

## Tools & Libraries Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-Learn

---

## Full Project Code

```python
# =========================
# 1. Import Libraries
# =========================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# =========================
# 2. Load Dataset
# =========================
dataset = pd.read_csv("salary_data.csv")

# =========================
# 3. Exploratory Data Analysis
# =========================
print(dataset.shape)
print(dataset.head())
print(dataset.tail())
print(dataset.info())
print(dataset.isnull().sum())
print(dataset.describe())

# =========================
# 4. Define Features and Target
# =========================
X = dataset[["YearsExperience"]]
y = dataset["Salary"]

# =========================
# 5. Split Dataset
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 6. Train Model
# =========================
model = LinearRegression()
model.fit(X_train, y_train)

# =========================
# 7. Predictions
# =========================
y_pred = model.predict(X_test)

# =========================
# 8. Evaluation
# =========================
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance")
print("------------------------")
print("Intercept:", model.intercept_)
print("Coefficient:", model.coef_[0])
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# =========================
# 9. Visualization
# =========================
plt.scatter(X, y, color="red", label="Actual Data")
plt.plot(X, model.predict(X), color="blue", label="Regression Line")

plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Salary vs Experience")
plt.legend()
plt.show()

# =========================
# 10. Prediction Example
# =========================
new_data = np.array([[1.1]])
prediction = model.predict(new_data)

print("Predicted Salary for 1.1 Years Experience:", prediction[0])
