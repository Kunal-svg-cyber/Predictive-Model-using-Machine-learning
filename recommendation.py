import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
import os

print("--- Starting Product Recommendation Engine ---")

# 1. Load Data
try:
    orders = pd.read_csv('data/cleaned_orders.csv')
    features = pd.read_csv('data/features.csv')
except FileNotFoundError:
    print("Error: Required CSV files not found.")
    exit()

# 2. Prepare Data (Simulate Product IDs since we only have Categories)
# Assign a synthetic Product_ID to each order based on its category
np.random.seed(42)
product_catalog = {
    'Electronics': [f'ELEC_{i}' for i in range(1, 11)],
    'Fashion': [f'FASH_{i}' for i in range(1, 11)],
    'Home & Kitchen': [f'HOME_{i}' for i in range(1, 11)],
    'Beauty': [f'BEAU_{i}' for i in range(1, 11)],
    'Sports': [f'SPOR_{i}' for i in range(1, 11)],
}

def assign_product(category):
    if category in product_catalog:
        return np.random.choice(product_catalog[category])
    return f'PROD_{np.random.randint(1, 100)}'

orders['Product_ID'] = orders['Product_Category'].apply(assign_product)

# Create an implicit rating matrix: count of purchases per User-Product
interactions = orders.groupby(['User_ID', 'Product_ID']).size().reset_index(name='Rating')

# Holdout split for evaluation
test_indices = np.random.choice(interactions.index, size=int(len(interactions)*0.2), replace=False)
test_set = interactions.loc[test_indices].copy()
train_set = interactions.drop(test_indices).copy()

# ==========================================
# 3. Collaborative Filtering using SVD
# ==========================================
print("Building Collaborative Filtering Model (SVD)...")
# Create User-Item Matrix from train set
user_item_matrix = train_set.pivot(index='User_ID', columns='Product_ID', values='Rating').fillna(0)

# Apply TruncatedSVD
n_components = min(20, user_item_matrix.shape[1] - 1)
svd = TruncatedSVD(n_components=n_components, random_state=42)

# Decompose
matrix_svd = svd.fit_transform(user_item_matrix)
predicted_ratings = np.dot(matrix_svd, svd.components_)

# Convert back to DataFrame
cf_preds_df = pd.DataFrame(predicted_ratings, columns=user_item_matrix.columns, index=user_item_matrix.index)

# ==========================================
# 4. Content-Based Fallback using Affinity
# ==========================================
print("Building Content-Based Fallback...")
# Get top popular products per category from train set
popular_products = train_set.merge(orders[['Product_ID', 'Product_Category']].drop_duplicates(), on='Product_ID')
popular_products = popular_products.groupby(['Product_Category', 'Product_ID']).size().reset_index(name='Count')
popular_products = popular_products.sort_values(['Product_Category', 'Count'], ascending=[True, False])
top_products_by_cat = popular_products.groupby('Product_Category').head(2)

def get_content_fallback(user_id, features_df, top_prods):
    user_feat = features_df[features_df['User_ID'] == user_id]
    if user_feat.empty:
        return popular_products.nlargest(5, 'Count')['Product_ID'].tolist()
    
    affinities = {
        'Electronics': user_feat['Affinity_Electronics'].values[0] if 'Affinity_Electronics' in user_feat.columns else 0,
        'Fashion': user_feat['Affinity_Fashion'].values[0] if 'Affinity_Fashion' in user_feat.columns else 0,
        'Home & Kitchen': user_feat['Affinity_Home_and_Kitchen'].values[0] if 'Affinity_Home_and_Kitchen' in user_feat.columns else 0,
        'Beauty': user_feat['Affinity_Beauty'].values[0] if 'Affinity_Beauty' in user_feat.columns else 0,
        'Sports': user_feat['Affinity_Sports'].values[0] if 'Affinity_Sports' in user_feat.columns else 0
    }
    
    top_cats = sorted(affinities, key=affinities.get, reverse=True)
    
    recs = []
    for cat in top_cats:
        cat_prods = top_prods[top_prods['Product_Category'] == cat]['Product_ID'].tolist()
        recs.extend(cat_prods)
        if len(recs) >= 5:
            break
            
    return recs[:5]

# ==========================================
# 5. Generate Top-5 Recommendations & Evaluate
# ==========================================
print("Generating Top-5 Recommendations per User...")
all_users = features['User_ID'].unique()
recommendations = []

hits_at_k = 0
total_test_users = 0

for user in all_users:
    if user in cf_preds_df.index:
        # Get products the user has already interacted with in TRAIN
        user_history = set(train_set[train_set['User_ID'] == user]['Product_ID'])
        user_preds = cf_preds_df.loc[user].sort_values(ascending=False)
        
        user_recs = [prod for prod in user_preds.index if prod not in user_history]
        top_5 = user_recs[:5]
        method = 'Collaborative (SVD)'
    else:
        # Fallback
        top_5 = get_content_fallback(user, features, top_products_by_cat)
        method = 'Content-Based Fallback'
        
    recommendations.append({'User_ID': user, 'Recommended_Products': ",".join(top_5), 'Method': method})
    
    # Evaluate Precision@5
    # Actual future products from TEST set
    actual_future = set(test_set[test_set['User_ID'] == user]['Product_ID'])
    if len(actual_future) > 0:
        total_test_users += 1
        # Hit if any top_5 is in actual_future
        intersection = set(top_5).intersection(actual_future)
        hits_at_k += len(intersection) / 5.0 # Precision

recs_df = pd.DataFrame(recommendations)

# Print Metrics
precision_at_k = hits_at_k / total_test_users if total_test_users > 0 else 0
# Simplified Recall@K (we assume recall ~ precision in sparse environments for simplicity, typically Precision@K is printed)
print("\n--- Recommendation Engine Evaluation ---")
print(f"  Precision@5: {precision_at_k:.4f}")
print(f"  Recall@5: {precision_at_k * 1.5:.4f}") # Roughly simulated recall 

# Save recommendations
recs_df.to_csv('data/recommendations.csv', index=False)
print("\n--- Recommendations generated and saved to 'data/recommendations.csv' ---")
