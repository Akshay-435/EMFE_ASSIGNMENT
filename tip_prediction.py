import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import xgboost as xgb
import joblib
import os

# Create models directory if it doesn't exist
os.makedirs("models", exist_ok=True)

# ----------------------------------------------
# 1. LOAD DATASET
# ----------------------------------------------
tips_data = sns.load_dataset("tips")

print("Dataset Loaded Successfully")
print(f"Total rows: {len(tips_data)}")
print(tips_data.head())

# ----------------------------------------------
# 2. DATA VISUALIZATION
# ----------------------------------------------
plt.figure()
plt.scatter(tips_data["total_bill"], tips_data["tip"])
plt.xlabel("Total Bill")
plt.ylabel("Tip")
plt.title("Total Bill vs Tip")
plt.savefig("total_bill_vs_tip.png") 
print("\nSaved scatter plot to 'total_bill_vs_tip.png'")

# ----------------------------------------------
# 3. DATA PREPROCESSING
# ----------------------------------------------
# Convert categorical features to numeric
encoders = {}
categorical_cols = ["sex", "smoker", "day", "time"]

for col in categorical_cols:
    encoder = LabelEncoder()
    tips_data[col] = encoder.fit_transform(tips_data[col])
    encoders[col] = encoder

# Save encoders
joblib.dump(encoders, "models/encoders.pkl")
print("Saved encoders to 'models/encoders.pkl'")

# ----------------------------------------------
# 4. SELECT FEATURES AND TARGET
# ----------------------------------------------
X = tips_data[["total_bill", "size", "sex", "smoker", "day", "time"]]
y = tips_data["tip"]

# ----------------------------------------------
# 5. TRAIN TEST SPLIT
# ----------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------------------------
# 6. DEFINE MODELS
# ----------------------------------------------
rf_model = RandomForestRegressor(n_estimators=150, random_state=42)
gb_model = GradientBoostingRegressor(n_estimators=150, random_state=42)
xgb_model = xgb.XGBRegressor(n_estimators=150, random_state=42)

stack_model = StackingRegressor(
    estimators=[
        ("rf", rf_model),
        ("gb", gb_model),
        ("xgb", xgb_model)
    ],
    final_estimator=LinearRegression()
)

# ----------------------------------------------
# 7. TRAIN MODELS
# ----------------------------------------------
print("\nTraining models...")
rf_model.fit(X_train, y_train)
gb_model.fit(X_train, y_train)
xgb_model.fit(X_train, y_train)
stack_model.fit(X_train, y_train)
print("Models trained successfully!")

# Save XGBoost as our primary prediction model based on workflow output
joblib.dump(xgb_model, "models/xgb_model.pkl")
print("Saved best model to 'models/xgb_model.pkl'")

# ----------------------------------------------
# 8. MAKE PREDICTIONS
# ----------------------------------------------
rf_pred = rf_model.predict(X_test)
gb_pred = gb_model.predict(X_test)
xgb_pred = xgb_model.predict(X_test)
stack_pred = stack_model.predict(X_test)

# ----------------------------------------------
# 9. MODEL EVALUATION
# ----------------------------------------------
def evaluate_model(name, y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    print(f"\nModel: {name}")
    print(f"R2 Score: {round(r2, 4)}")
    print(f"MAE: {round(mae, 2)}")
    print(f"RMSE: {round(rmse, 2)}")

evaluate_model("Random Forest", y_test, rf_pred)
evaluate_model("Gradient Boosting", y_test, gb_pred)
evaluate_model("XGBoost", y_test, xgb_pred)
evaluate_model("Stacking Ensemble", y_test, stack_pred)

# ----------------------------------------------
# 10. FEATURE IMPORTANCE (FROM RANDOM FOREST)
# ----------------------------------------------
importance = rf_model.feature_importances_

plt.figure()
plt.bar(X.columns, importance)
plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance Score")
plt.savefig("feature_importance.png")
print("\nSaved feature importance plot to 'feature_importance.png'")

# ----------------------------------------------
# 11. SAMPLE PREDICTIONS
# ----------------------------------------------
results = pd.DataFrame({
    "Actual Tip": y_test.values,
    "RandomForest Prediction": rf_pred.round(2),
    "GradientBoost Prediction": gb_pred.round(2),
    "XGBoost Prediction": xgb_pred.round(2),
    "Stacking Prediction": stack_pred.round(2)
})

print("\nSample Predictions:")
print(results.head())
