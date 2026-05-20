import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve

print("--- Starting Churn Prediction Modeling ---")

# Setup directories
os.makedirs('models', exist_ok=True)
os.makedirs('reports/churn', exist_ok=True)
plt.style.use('dark_background')

# 1. Load Data
try:
    df = pd.read_csv('data/features.csv')
except FileNotFoundError:
    print("Error: features.csv not found.")
    exit()

# 2. Define Churn
# User is churned if Recency_Days > 90
df['Churn'] = (df['Recency_Days'] > 90).astype(int)
print(f"Churn Distribution:\n{df['Churn'].value_counts(normalize=True) * 100}")

# 3. Prepare Data for Modeling
# Drop target variable, identification columns, and Recency_Days (to prevent target leakage)
X = df.drop(columns=['User_ID', 'Churn', 'Is_Converted', 'Recency_Days'])
y = df['Churn']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler
joblib.dump(scaler, 'models/scaler.pkl')

# ==========================================
# 4. Model Training & Hyperparameter Tuning
# ==========================================
print("\nTraining and Tuning Models...")

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(random_state=42),
    'XGBoost': XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
}

params = {
    'Logistic Regression': {
        'C': [0.1, 1, 10]
    },
    'Random Forest': {
        'n_estimators': [50, 100],
        'max_depth': [5, 10, None]
    },
    'XGBoost': {
        'n_estimators': [50, 100],
        'learning_rate': [0.01, 0.1],
        'max_depth': [3, 5]
    }
}

best_models = {}
results = []

for name, model in models.items():
    print(f"Tuning {name}...")
    # Use scaled data for Logistic Regression; trees don't strictly need it but it's fine
    X_tr = X_train_scaled if name == 'Logistic Regression' else X_train
    
    grid = GridSearchCV(model, params[name], cv=3, scoring='roc_auc', n_jobs=-1)
    grid.fit(X_tr, y_train)
    best_models[name] = grid.best_estimator_
    
    # Evaluate on test set
    X_te = X_test_scaled if name == 'Logistic Regression' else X_test
    y_pred = best_models[name].predict(X_te)
    y_prob = best_models[name].predict_proba(X_te)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    
    results.append({
        'Model': name,
        'Accuracy': acc,
        'F1-Score': f1,
        'AUC-ROC': auc
    })
    print(f"  Best Params: {grid.best_params_}")
    print(f"  AUC-ROC: {auc:.4f}")

results_df = pd.DataFrame(results).set_index('Model')
print("\n--- Final Model Comparison ---")
print(results_df)

# Select best model based on AUC-ROC
best_model_name = results_df['AUC-ROC'].idxmax()
best_model = best_models[best_model_name]
print(f"\nBest Model Selected: {best_model_name}")

# Save the best model
joblib.dump(best_model, 'models/churn_model.pkl')
print("Model saved to 'models/churn_model.pkl'")

# ==========================================
# 5. Visualizations for Best Model
# ==========================================
X_te_best = X_test_scaled if best_model_name == 'Logistic Regression' else X_test
y_pred_best = best_model.predict(X_te_best)
y_prob_best = best_model.predict_proba(X_te_best)[:, 1]

# 1. Confusion Matrix
plt.figure(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title(f'Confusion Matrix: {best_model_name}')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('reports/churn/1_confusion_matrix.png')
plt.close()

# 2. ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob_best)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='cyan', lw=2, label=f'ROC Curve (AUC = {results_df.loc[best_model_name, "AUC-ROC"]:.3f})')
plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title(f'ROC Curve: {best_model_name}')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('reports/churn/2_roc_curve.png')
plt.close()

# 3. Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_test, y_prob_best)
plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color='magenta', lw=2)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title(f'Precision-Recall Curve: {best_model_name}')
plt.tight_layout()
plt.savefig('reports/churn/3_precision_recall.png')
plt.close()

# 4. Feature Importance (If tree-based)
if best_model_name in ['Random Forest', 'XGBoost']:
    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.title("Feature Importances")
    plt.bar(range(min(10, len(importances))), importances[indices][:10], color='lightgreen', align="center")
    plt.xticks(range(min(10, len(importances))), [X.columns[i] for i in indices][:10], rotation=45, ha='right')
    plt.xlim([-1, min(10, len(importances))])
    plt.tight_layout()
    plt.savefig('reports/churn/4_feature_importance.png')
    plt.close()

print("--- Evaluation Plots Saved in 'reports/churn/' ---")
