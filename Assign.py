import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import joblib

import streamlit as st

# File Paths
input_dir = r"D:\ML_practice\3rd_eye\Assign\Assign_input"
output_dir = r"D:\ML_practice\3rd_eye\Assign\Assign_output"

mat_file = os.path.join(input_dir, "student-mat.csv")
por_file = os.path.join(input_dir, "student-por.csv")

# 1. Read Data
df_mat = pd.read_csv(mat_file, sep=";")
df_por = pd.read_csv(por_file, sep=";")
df = pd.concat([df_mat, df_por], ignore_index=True)

# 2. Preprocess
df.fillna(method='ffill', inplace=True)

# Encode categoricals
for col in df.select_dtypes(include='object'):
    df[col] = LabelEncoder().fit_transform(df[col])

# 3. EDA (Commented out for Streamlit deployment)
# sns.heatmap(df.corr(), cmap='coolwarm')
# plt.title("Correlation Heatmap")
# plt.show()

# 4. Model Training

X = df.drop("G3", axis=1)
y = df["G3"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "LinearRegression": LinearRegression(),
    "DecisionTree": DecisionTreeRegressor(),
    "RandomForest": RandomForestRegressor(),
    "GradientBoosting": GradientBoostingRegressor(),
    "Ridge": Ridge(),
    "Lasso": Lasso()
}

results = []
feature_importance_df = pd.DataFrame(index=X.columns)

best_model = None
best_r2 = -np.inf

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    results.append({
        "Model": name,
        "R2 Score": r2,
        "MAE": mae,
        "RMSE": rmse
    })

    # Feature importances
    if hasattr(model, "feature_importances_"):
        feature_importance_df[name] = model.feature_importances_
    elif hasattr(model, "coef_"):
        feature_importance_df[name] = np.abs(model.coef_)

    # Save best model
    if r2 > best_r2:
        best_r2 = r2
        best_model = model
        joblib.dump(best_model, os.path.join(output_dir, "best_model.pkl"))
        joblib.dump(list(X.columns), os.path.join(output_dir, "features_used.pkl"))

# Save model comparison and feature importances
results_df = pd.DataFrame(results)
results_df.to_csv(os.path.join(output_dir, "model_performance.csv"), index=False)
feature_importance_df.to_csv(os.path.join(output_dir, "feature_importance_all_models.csv"))

# 5. Streamlit App

st.title("Student Final Grade (G3) Predictor")
st.markdown("Use the toggle below to choose prediction mode:")

mode = st.radio("Select Prediction Mode", ["Single Student", "All Students"])

# Load model and columns
model = joblib.load(os.path.join(output_dir, "best_model.pkl"))
features_used = joblib.load(os.path.join(output_dir, "features_used.pkl"))

if mode == "Single Student":
    user_input = {}
    for feature in features_used:
        if feature in ['G1', 'G2', 'absences']:
            val = st.slider(f"{feature}", 0, 30, 10)
        elif feature == 'studytime':
            val = st.selectbox(f"{feature} (1 = <2 hrs, 4 = >10 hrs)", [1, 2, 3, 4])
        elif feature == 'failures':
            val = st.number_input(f"{feature}", 0, 4, 0)
        elif feature == 'health':
            val = st.slider(f"{feature}", 1, 5, 3)
        else:
            val = st.number_input(f"{feature}", 0, 1, 0)
        user_input[feature] = val

    input_df = pd.DataFrame([user_input])

    if st.button("Predict"):
        pred = model.predict(input_df)[0]
        st.success(f"Predicted Final Grade (G3): **{round(pred, 2)}** out of 20")

else:
    if st.button("Predict for All Students"):
        preds = model.predict(X)
        df_output = df.copy()
        df_output["Predicted_G3"] = preds
        st.dataframe(df_output[["G1", "G2", "studytime", "failures", "absences", "Predicted_G3"]])
        df_output.to_csv(os.path.join(output_dir, "student_predictions.csv"), index=False)
        st.success("All student predictions saved to student_predictions.csv")
