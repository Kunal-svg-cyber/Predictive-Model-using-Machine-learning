import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib
import os

print("--- Starting SHAP Explainability ---")
os.makedirs('reports/shap', exist_ok=True)
plt.style.use('default')

# 1. Load Data and Model
try:
    df = pd.read_csv('data/features.csv')
    model = joblib.load('models/churn_model.pkl')
except FileNotFoundError:
    print("Error: features.csv or churn_model.pkl not found.")
    exit()

# Target and features matching what was used in training
df['Churn'] = (df['Recency_Days'] > 90).astype(int)
X = df.drop(columns=['User_ID', 'Churn', 'Is_Converted', 'Recency_Days'])

# 2. Create SHAP Explainer
print("Calculating SHAP values...")
# Since best_model is a RandomForestClassifier
explainer = shap.TreeExplainer(model)

# For performance, just explain a sample of 200 instances for summary plots
X_sample = shap.sample(X, 200, random_state=42)
shap_values = explainer.shap_values(X_sample)

# Note: In newer versions of SHAP for sklearn RF, explainer.shap_values() returns a list [shap_values_class_0, shap_values_class_1]
if isinstance(shap_values, list):
    shap_values_churn = shap_values[1] # We want to explain probability of churn (class 1)
else:
    shap_values_churn = shap_values

# 3. Generate Summary Plot
print("Generating SHAP Summary Plot...")
plt.figure()
shap.summary_plot(shap_values_churn, X_sample, show=False)
plt.title("SHAP Summary Plot")
plt.tight_layout()
plt.savefig('reports/shap/1_shap_summary.png', bbox_inches='tight', dpi=300)
plt.close()

# 4. Generate Feature Importance Bar Chart
print("Generating SHAP Feature Importance Bar Chart...")
plt.figure()
shap.summary_plot(shap_values_churn, X_sample, plot_type="bar", show=False)
plt.title("SHAP Feature Importance")
plt.tight_layout()
plt.savefig('reports/shap/2_shap_importance.png', bbox_inches='tight', dpi=300)
plt.close()

# 5. Generate Waterfall Plot for a single individual
print("Generating Waterfall Plot for Individual Prediction...")
# explainer(X) is the modern API which returns an Explanation object needed for waterfall
explainer_obj = explainer(X_sample)
if len(explainer_obj.shape) > 2:
    # 3D tensor (samples, features, classes), slice to class 1
    exp = explainer_obj[..., 1]
else:
    exp = explainer_obj

plt.figure(figsize=(10, 6))
shap.waterfall_plot(exp[0], show=False)
plt.tight_layout()
plt.savefig('reports/shap/3_shap_waterfall.png', bbox_inches='tight', dpi=300)
plt.close()

# Top 5 Features
mean_abs_shap = np.abs(shap_values_churn).mean(axis=0)
top_5_idx = np.argsort(mean_abs_shap)[-5:][::-1]
# Convert top_5_idx to list if it's 2D or just index properly
top_5_features = [X.columns[i] for i in top_5_idx.flatten()]

print("\n--- SHAP Explanations Complete! ---")
print(f"Top 5 Features driving Churn: {top_5_features}")
