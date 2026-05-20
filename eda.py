import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set plotting style
plt.style.use('dark_background')
sns.set_palette("husl")
os.makedirs('reports/eda', exist_ok=True)

print("--- Starting Exploratory Data Analysis ---")

# 1. Load Data
try:
    users = pd.read_csv('data/cleaned_users.csv')
    sessions = pd.read_csv('data/cleaned_sessions.csv')
    orders = pd.read_csv('data/cleaned_orders.csv')
except FileNotFoundError:
    print("Error: Cleaned CSV files not found. Please ensure data is generated.")
    exit()

# 2. Merge Data for full analysis
# Merge sessions with users
df = sessions.merge(users, on='User_ID', how='inner')
# Merge with orders (left join to keep all sessions)
df = df.merge(orders, on=['Session_ID', 'User_ID'], how='left')
# Create target variable again for EDA purposes
df['Made_Purchase'] = df['Order_ID'].notna().astype(int)
# Fill Order_Amount with 0 for non-purchases
df['Order_Amount'] = df['Order_Amount'].fillna(0)

# ==========================================
# 1. Univariate Analysis
# ==========================================
print("Generating Univariate Plots...")

# Plot 1: Age Distribution
plt.figure(figsize=(10, 6))
sns.histplot(data=df.drop_duplicates('User_ID'), x='Age', bins=20, kde=True, color='cyan')
plt.title('Age Distribution of Unique Users')
plt.xlabel('Age (Normalized)')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('reports/eda/1_age_distribution.png')
plt.close()

# Plot 2: Device Type Usage
plt.figure(figsize=(8, 6))
sns.countplot(data=df, x='Device_Type', palette='Set2')
plt.title('Session Distribution by Device Type')
plt.tight_layout()
plt.savefig('reports/eda/2_device_type_distribution.png')
plt.close()

# ==========================================
# 2. Bivariate Analysis
# ==========================================
print("Generating Bivariate Plots...")

# Plot 3: Time Spent vs. Conversion (Boxplot)
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x='Made_Purchase', y='Time_Spent_Minutes', palette='coolwarm')
plt.title('Time Spent in Session vs. Purchase Decision')
plt.xlabel('Made Purchase (0 = No, 1 = Yes)')
plt.ylabel('Time Spent (Normalized)')
plt.tight_layout()
plt.savefig('reports/eda/3_time_spent_vs_purchase.png')
plt.close()

# Plot 4: Pages Visited vs. Device Type
plt.figure(figsize=(10, 6))
sns.violinplot(data=df, x='Device_Type', y='Pages_Visited', palette='pastel')
plt.title('Pages Visited Distribution by Device Type')
plt.tight_layout()
plt.savefig('reports/eda/4_pages_visited_by_device.png')
plt.close()

# ==========================================
# 3. Correlation Heatmap
# ==========================================
print("Generating Correlation Heatmap...")

# Plot 5: Correlation Matrix
plt.figure(figsize=(10, 8))
# Select numerical columns including target
numerical_cols = ['Age', 'Time_Spent_Minutes', 'Pages_Visited', 'Order_Amount', 'Made_Purchase']
corr = df[numerical_cols].corr()
sns.heatmap(corr, annot=True, cmap='magma', fmt=".2f", linewidths=0.5)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('reports/eda/5_correlation_heatmap.png')
plt.close()

# ==========================================
# 4. Customer Purchase Behavior Trends
# ==========================================
print("Generating Purchase Behavior Trends...")

# Plot 6: Conversion Rate by Gender
plt.figure(figsize=(8, 6))
conversion_by_gender = df.groupby('Gender')['Made_Purchase'].mean().reset_index()
sns.barplot(data=conversion_by_gender, x='Gender', y='Made_Purchase', palette='viridis')
plt.title('Conversion Rate by Gender')
plt.ylabel('Conversion Rate (%)')
plt.gca().set_yticklabels(['{:.0f}%'.format(x*100) for x in plt.gca().get_yticks()])
plt.tight_layout()
plt.savefig('reports/eda/6_conversion_by_gender.png')
plt.close()

# ==========================================
# 5. Top Categories by Revenue
# ==========================================
print("Generating Top Categories by Revenue...")

# Plot 7: Revenue by Product Category
plt.figure(figsize=(10, 6))
revenue_by_cat = orders.groupby('Product_Category')['Order_Amount'].sum().sort_values(ascending=False).reset_index()
sns.barplot(data=revenue_by_cat, y='Product_Category', x='Order_Amount', palette='rocket')
plt.title('Total Revenue by Product Category')
plt.xlabel('Total Revenue ($)')
plt.ylabel('Product Category')
plt.tight_layout()
plt.savefig('reports/eda/7_revenue_by_category.png')
plt.close()

# ==========================================
# 6. Session Engagement Patterns
# ==========================================
print("Generating Session Engagement Patterns...")

# Plot 8: Scatterplot of Time Spent vs Pages Visited colored by Purchase
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='Time_Spent_Minutes', y='Pages_Visited', hue='Made_Purchase', alpha=0.6, palette='Set1')
plt.title('Session Engagement: Time Spent vs Pages Visited')
plt.xlabel('Time Spent (Normalized)')
plt.ylabel('Pages Visited (Normalized)')
plt.legend(title='Made Purchase', loc='upper left')
plt.tight_layout()
plt.savefig('reports/eda/8_session_engagement.png')
plt.close()

print("--- EDA Complete! 8 visualizations saved in 'reports/eda/' directory. ---")
