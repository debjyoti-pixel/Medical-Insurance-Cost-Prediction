import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

df = pd.read_csv("insurance.csv")
print(df.head())


print(df.tail())


print("\nShape:", df.shape)


print("\nInformation:")
print(df.info())


print("\nSummary:")
print(df.describe())


print("\nMissing Values:")
print(df.isnull().sum())

le = LabelEncoder()


df['sex'] = le.fit_transform(df['sex'])
df['smoker'] = le.fit_transform(df['smoker'])
df['region'] = le.fit_transform(df['region'])


print(df.head())

X = df.drop("charges", axis=1)


y = df["charges"]

print("Features (X):")
print(X.head())

print("\nTarget (y):")
print(y.head())

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
# Create the Linear Regression model
model = LinearRegression()


model.fit(X_train, y_train)

print("Model trained successfully!")

y_pred = model.predict(X_test)

print("First 10 Predictions:")
print(y_pred[:10])
comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

print(comparison.head(10))
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)


print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)
print("R2 Score:", r2)

new_person = [[25, 1, 28.5, 0, 0, 2]]

prediction = model.predict(new_person)

print("Predicted Insurance Charge:", prediction[0])