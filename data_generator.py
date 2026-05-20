import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import os

# Set random seed for reproducibility
np.random.seed(42)

# Create directories
os.makedirs('data', exist_ok=True)
os.makedirs('reports', exist_ok=True)

# 1. DATA GENERATION
def generate_synthetic_data(num_users=1000, num_sessions=5000):
    print("--- Generating Synthetic E-Commerce Data ---")
    
    # Users Table
    user_ids = np.arange(1, num_users + 1)
    ages = np.random.randint(18, 70, size=num_users)
    genders = np.random.choice(['M', 'F', 'Other'], size=num_users, p=[0.45, 0.45, 0.1])
    
    users = pd.DataFrame({'User_ID': user_ids, 'Age': ages, 'Gender': genders})
    
    # Sessions Table
    session_ids = np.arange(1, num_sessions + 1)
    session_users = np.random.choice(user_ids, size=num_sessions)
    time_spent = np.random.gamma(shape=2.0, scale=5.0, size=num_sessions) # Right skewed
    pages_visited = np.random.poisson(lam=5, size=num_sessions) + 1
    device_type = np.random.choice(['Desktop', 'Mobile', 'Tablet'], size=num_sessions, p=[0.5, 0.4, 0.1])
    
    # Introduce some artificial correlation: Desktop users spend more time
    time_spent = np.where(device_type == 'Desktop', time_spent * 1.5, time_spent)
    
    # New features for behavioral analysis
    start_date = pd.to_datetime('2023-01-01')
    session_dates = start_date + pd.to_timedelta(np.random.randint(0, 365, size=num_sessions), unit='D')
    product_clicks = np.random.poisson(lam=pages_visited * 1.5)  # More pages, more clicks
    cart_additions = np.where(product_clicks > 5, np.random.poisson(lam=1), 0) # Only add to cart if clicked enough
    
    sessions = pd.DataFrame({
        'Session_ID': session_ids,
        'User_ID': session_users,
        'Session_Date': session_dates,
        'Time_Spent_Minutes': time_spent,
        'Pages_Visited': pages_visited,
        'Product_Clicks': product_clicks,
        'Cart_Additions': cart_additions,
        'Device_Type': device_type
    })
    
    # Orders Table (roughly 20% of sessions result in an order)
    num_orders = int(num_sessions * 0.2)
    order_sessions = np.random.choice(session_ids, size=num_orders, replace=False)
    order_amounts = np.random.lognormal(mean=3.5, sigma=0.8, size=num_orders) # Lognormal for prices
    product_categories = np.random.choice(['Electronics', 'Fashion', 'Home & Kitchen', 'Beauty', 'Sports'], size=num_orders, p=[0.3, 0.25, 0.2, 0.15, 0.1])
    
    orders = pd.DataFrame({
        'Order_ID': np.arange(1, num_orders + 1),
        'Session_ID': order_sessions,
        'Order_Amount': order_amounts,
        'Product_Category': product_categories
    })
    
    # Merge tables to create a flat analytical dataset
    df = sessions.merge(users, on='User_ID', how='left')
    df = df.merge(orders, on='Session_ID', how='left')
    
    # Create target variable: Made_Purchase
    df['Made_Purchase'] = df['Order_ID'].notna().astype(int)
    
    # INTRODUCE NOISE (Missing values, Duplicates, Outliers)
    # 1. Missing Values
    mask = np.random.rand(len(df)) < 0.05
    df.loc[mask, 'Age'] = np.nan
    mask = np.random.rand(len(df)) < 0.03
    df.loc[mask, 'Device_Type'] = np.nan
    
    # 2. Outliers
    df.loc[0:10, 'Time_Spent_Minutes'] = 5000  # Extreme outlier
    df.loc[100:110, 'Pages_Visited'] = 500     # Extreme outlier
    
    # 3. Duplicates
    df = pd.concat([df, df.sample(50, random_state=42)], ignore_index=True)
    
    df.to_csv('data/raw_ecommerce_data.csv', index=False)
    print("Raw data generated and saved to 'data/raw_ecommerce_data.csv'\n")
    return df

# 2. DATA CLEANING
def clean_data(df):
    print("--- Starting Data Cleaning ---")
    
    # Report before cleaning
    print(f"Initial Shape: {df.shape}")
    print(f"Missing Values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    print(f"Duplicates: {df.duplicated().sum()}")
    
    # a. Drop Duplicates
    df_clean = df.drop_duplicates().copy()
    print("Dropped duplicates.")
    
    # b. Handle Missing Values
    # Impute Age with median
    df_clean.loc[:, 'Age'] = df_clean['Age'].fillna(df_clean['Age'].median())
    # Impute Device_Type with mode
    df_clean.loc[:, 'Device_Type'] = df_clean['Device_Type'].fillna(df_clean['Device_Type'].mode()[0])
    
    # Order_Amount and Order_ID are NaN when Made_Purchase == 0, set amount to 0
    df_clean.loc[:, 'Order_Amount'] = df_clean['Order_Amount'].fillna(0)
    
    # c. Treat Outliers using IQR Capping
    numerical_cols = ['Time_Spent_Minutes', 'Pages_Visited', 'Age']
    df_clean[numerical_cols] = df_clean[numerical_cols].astype(float)
    
    for col in numerical_cols:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Capping
        df_clean.loc[:, col] = np.where(df_clean[col] > upper_bound, upper_bound, 
                               np.where(df_clean[col] < lower_bound, lower_bound, df_clean[col]))
    
    print("Handled missing values and capped outliers using IQR.")
    
    # d. Normalization
    scaler = StandardScaler()
    # Normalize specified continuous features
    cols_to_normalize = ['Time_Spent_Minutes', 'Pages_Visited', 'Age']
    df_clean[cols_to_normalize] = scaler.fit_transform(df_clean[cols_to_normalize])
    
    print("Normalized numerical columns using StandardScaler.")
    print(f"Cleaned Shape: {df_clean.shape}\n")
    
    # Save flat file
    df_clean.to_csv('data/cleaned_ecommerce_data.csv', index=False)
    
    # Save separate files
    users_clean = df_clean[['User_ID', 'Age', 'Gender']].drop_duplicates()
    users_clean.to_csv('data/cleaned_users.csv', index=False)
    
    sessions_clean = df_clean[['Session_ID', 'User_ID', 'Session_Date', 'Time_Spent_Minutes', 'Pages_Visited', 'Product_Clicks', 'Cart_Additions', 'Device_Type']].drop_duplicates()
    sessions_clean.to_csv('data/cleaned_sessions.csv', index=False)
    
    orders_clean = df_clean[df_clean['Made_Purchase'] == 1][['Order_ID', 'User_ID', 'Session_ID', 'Order_Amount', 'Product_Category']].drop_duplicates()
    orders_clean.to_csv('data/cleaned_orders.csv', index=False)
    
    return df_clean

# 3. REPORTING AND PLOTS
def generate_reports(df_raw, df_clean):
    print("--- Generating Data Quality Report and Plots ---")
    
    with open('reports/data_quality_report.txt', 'w') as f:
        f.write("=== DATA QUALITY REPORT ===\n\n")
        f.write("1. Raw Data Overview\n")
        f.write(f"Rows: {df_raw.shape[0]}, Columns: {df_raw.shape[1]}\n")
        f.write(f"Missing Values:\n{df_raw.isnull().sum().to_string()}\n")
        f.write(f"Duplicates: {df_raw.duplicated().sum()}\n\n")
        
        f.write("2. Cleaned Data Overview\n")
        f.write(f"Rows: {df_clean.shape[0]}, Columns: {df_clean.shape[1]}\n")
        f.write(f"Missing Values:\n{df_clean.isnull().sum().to_string()}\n")
        f.write(f"Duplicates: {df_clean.duplicated().sum()}\n\n")
        
        f.write("3. Statistical Summary (Cleaned)\n")
        f.write(df_clean.describe().to_string())
    
    print("Data quality report saved to 'reports/data_quality_report.txt'")
    
    # Plots
    plt.style.use('dark_background') # Align with our dark mode theme
    
    # 1. Distribution of Target Variable
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df_clean, x='Made_Purchase', hue='Made_Purchase', palette='viridis', legend=False)
    plt.title("Purchase Distribution (Conversion Rate)")
    plt.savefig('reports/purchase_distribution.png')
    plt.close()
    
    # 2. Before/After Boxplots for Outliers (Time Spent)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.boxplot(data=df_raw, y='Time_Spent_Minutes', ax=axes[0], color='salmon')
    axes[0].set_title("Raw Data: Time Spent (with Outliers)")
    
    sns.boxplot(data=df_clean, y='Time_Spent_Minutes', ax=axes[1], color='lightgreen')
    axes[1].set_title("Cleaned Data: Time Spent (IQR Capped & Scaled)")
    plt.tight_layout()
    plt.savefig('reports/outlier_treatment_comparison.png')
    plt.close()

    # 3. Correlation Heatmap
    plt.figure(figsize=(10, 8))
    # Select only numeric columns for correlation matrix
    numeric_df = df_clean.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.savefig('reports/correlation_heatmap.png')
    plt.close()
    
    print("Plots saved to 'reports/' directory.")

if __name__ == "__main__":
    raw_df = generate_synthetic_data()
    cleaned_df = clean_data(raw_df)
    generate_reports(raw_df, cleaned_df)
    print("--- Data Collection & Cleaning Phase Complete ---")
