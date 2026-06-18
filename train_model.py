import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
import joblib

# Load dataset
data = pd.read_csv("crop_price.csv")

# Features and Target
X = data[["Month", "Rainfall", "Production", "Demand"]]
y = data["Price"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction on test data
y_pred = model.predict(X_test)

# Evaluation
print("R2 Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))

# Save model
joblib.dump(model, "crop_price_model.pkl")

print("\nEnter Crop Details:")

month = int(input("Enter Month (1-12): "))
rainfall = float(input("Enter Rainfall (mm): "))
production = float(input("Enter Production (tons): "))
demand = float(input("Enter Demand (tons): "))
# Predict new crop price
new_data = pd.DataFrame(
    [[month, rainfall, production, demand]],
    columns=["Month", "Rainfall", "Production", "Demand"]
)

predicted_price = model.predict(new_data)

print("\nPredicted Crop Price:")
print(f"₹ {predicted_price[0]:.2f} per kg")