import pandas as pd
import numpy as np

print("--- Starting Feature Engineering ---")

# 1. Load Cleaned Data
users = pd.read_csv('data/cleaned_users.csv')
sessions = pd.read_csv('data/cleaned_sessions.csv')
orders = pd.read_csv('data/cleaned_orders.csv')

# Convert dates
sessions['Session_Date'] = pd.to_datetime(sessions['Session_Date'])

# Merge sessions and orders to identify which sessions resulted in an order
sessions_orders = sessions.merge(orders, on=['Session_ID', 'User_ID'], how='left')
sessions_orders['Made_Purchase'] = sessions_orders['Order_ID'].notna().astype(int)
sessions_orders['Order_Amount'] = sessions_orders['Order_Amount'].fillna(0)

# ==========================================
# 1. RFM (Recency, Frequency, Monetary)
# ==========================================
print("Calculating RFM scores...")
# Assume today is one day after the max session date
current_date = sessions['Session_Date'].max() + pd.Timedelta(days=1)

# Group by User
user_stats = sessions_orders.groupby('User_ID').agg(
    Last_Session_Date=('Session_Date', 'max'),
    Total_Sessions=('Session_ID', 'count'),
    Total_Spent=('Order_Amount', 'sum'),
    Total_Purchases=('Made_Purchase', 'sum')
).reset_index()

# Calculate RFM
user_stats['Recency_Days'] = (current_date - user_stats['Last_Session_Date']).dt.days
user_stats['Frequency'] = user_stats['Total_Purchases']
user_stats['Monetary'] = user_stats['Total_Spent']

# Drop intermediate columns
rfm = user_stats[['User_ID', 'Recency_Days', 'Frequency', 'Monetary']].copy()

# ==========================================
# 2. Behavioral Features
# ==========================================
print("Calculating Behavioral Features...")
# CTR: Product_Clicks / Pages_Visited
sessions_orders['CTR'] = sessions_orders['Product_Clicks'] / sessions_orders['Pages_Visited'].replace(0, 1)

# Cart Abandonment: Added to cart but didn't purchase
sessions_orders['Abandoned_Cart'] = ((sessions_orders['Cart_Additions'] > 0) & (sessions_orders['Made_Purchase'] == 0)).astype(int)

behavioral_stats = sessions_orders.groupby('User_ID').agg(
    Avg_Session_Duration=('Time_Spent_Minutes', 'mean'),
    Total_Pages_Visited=('Pages_Visited', 'sum'),
    Total_Product_Clicks=('Product_Clicks', 'sum'),
    Total_Cart_Additions=('Cart_Additions', 'sum'),
    Total_Abandoned_Carts=('Abandoned_Cart', 'sum'),
    Avg_CTR=('CTR', 'mean')
).reset_index()

# Cart Abandonment Rate
behavioral_stats['Cart_Abandonment_Rate'] = behavioral_stats['Total_Abandoned_Carts'] / behavioral_stats['Total_Cart_Additions'].replace(0, 1)

# ==========================================
# 3. Category Affinity Scores
# ==========================================
print("Calculating Category Affinity Scores...")
# Calculate how many purchases a user made in each category
if not orders.empty:
    category_affinity = pd.crosstab(orders['User_ID'], orders['Product_Category'])
    # Rename columns to represent affinity
    category_affinity.columns = [f'Affinity_{cat.replace(" ", "_")}' for cat in category_affinity.columns]
    category_affinity.reset_index(inplace=True)
else:
    # Fallback if no orders exist
    category_affinity = pd.DataFrame({'User_ID': users['User_ID']})

# ==========================================
# 4. Merging Everything
# ==========================================
print("Merging Master Feature Matrix...")
# Start with base users
master_features = users.copy()

# Add RFM
master_features = master_features.merge(rfm, on='User_ID', how='left')

# Add Behavioral
master_features = master_features.merge(behavioral_stats, on='User_ID', how='left')

# Add Category Affinity
master_features = master_features.merge(category_affinity, on='User_ID', how='left')
# Fill NA for category affinity with 0
affinity_cols = [col for col in master_features.columns if col.startswith('Affinity_')]
master_features[affinity_cols] = master_features[affinity_cols].fillna(0)

# Create Target Variable (Did they make a purchase overall? Or predict next purchase?)
# For simplicity, we will predict if a user is a "High Value Customer" (Top 25% by Monetary value)
# Or we can predict Conversion Propensity (Did they buy in the last 30 days?)
# Since this is a classification problem, let's create a target: Is_Converted (Frequency > 0)
master_features['Is_Converted'] = (master_features['Frequency'] > 0).astype(int)

# ==========================================
# 5. Encoding Categorical Variables
# ==========================================
print("Encoding Categorical Variables...")
# One-hot encode Gender
master_features = pd.get_dummies(master_features, columns=['Gender'], drop_first=True)

# Also get the most common Device Type for the user
favorite_device = sessions.groupby('User_ID')['Device_Type'].agg(lambda x: x.mode()[0]).reset_index()
favorite_device.rename(columns={'Device_Type': 'Favorite_Device'}, inplace=True)
master_features = master_features.merge(favorite_device, on='User_ID', how='left')

# One-hot encode Favorite Device
master_features = pd.get_dummies(master_features, columns=['Favorite_Device'], drop_first=True)

# Clean up column names (remove spaces and special chars)
master_features.columns = [col.replace(' ', '_').replace('&', 'and') for col in master_features.columns]

# Ensure all boolean dummy columns are integer 0/1
for col in master_features.select_dtypes(include=['bool']).columns:
    master_features[col] = master_features[col].astype(int)

print(f"Master Feature Matrix Shape: {master_features.shape}")
print(f"Features: {list(master_features.columns)}")

# Save to features.csv
master_features.to_csv('data/features.csv', index=False)
print("--- Feature Engineering Complete! Saved to 'data/features.csv' ---")
