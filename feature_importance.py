import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("car_prediction_data.csv")

# Remove Car_Name
df = df.drop("Car_Name", axis=1)

# Encode categorical columns
le = LabelEncoder()

df["Fuel_Type"] = le.fit_transform(df["Fuel_Type"])
df["Seller_Type"] = le.fit_transform(df["Seller_Type"])
df["Transmission"] = le.fit_transform(df["Transmission"])

# Features and Target
X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Feature Importance
importance = model.coef_

# Plot
plt.figure(figsize=(8,5))
plt.bar(X.columns, importance)
plt.title("Feature Importance")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()