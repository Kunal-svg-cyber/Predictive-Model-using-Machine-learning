import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set page config
st.set_page_config(page_title="E-Commerce ML Dashboard", page_icon="🛒", layout="wide")

# Load CSS for better visuals
st.markdown("""
    <style>
    .main {
        background-color: #0E1117;
    }
    .kpi-card {
        background-color: #1E2127;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    .kpi-title {
        color: #888;
        font-size: 14px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .kpi-value {
        color: #fff;
        font-size: 32px;
        font-weight: bold;
        margin-top: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# Cache data loading
@st.cache_data
def load_data():
    features = pd.read_csv('data/features.csv')
    segments = pd.read_csv('data/segmented_customers.csv')
    recs = pd.read_csv('data/recommendations.csv')
    # Load orders to calculate revenue
    orders = pd.read_csv('data/cleaned_orders.csv')
    return features, segments, recs, orders

@st.cache_resource
def load_model():
    model = joblib.load('models/churn_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    return model, scaler

try:
    features_df, segments_df, recs_df, orders_df = load_data()
    churn_model, scaler = load_model()
except FileNotFoundError:
    st.error("Data or Models not found. Please run the ML pipelines first.")
    st.stop()

# Sidebar Navigation
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3081/3081840.png", width=100)
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", [
    "Overview (KPIs)", 
    "Customer Segments", 
    "Churn Prediction Engine", 
    "Product Recommendations", 
    "Model Performance"
])

# ==========================================
# PAGE 1: OVERVIEW
# ==========================================
if page == "Overview (KPIs)":
    st.title("📊 Platform Overview")
    st.markdown("Welcome to the E-Commerce Machine Learning Dashboard. Here are the core metrics:")
    
    col1, col2, col3, col4 = st.columns(4)
    
    total_users = len(features_df)
    total_revenue = orders_df['Order_Amount'].sum()
    features_df['Churn'] = (features_df['Recency_Days'] > 90).astype(int)
    churn_rate = features_df['Churn'].mean() * 100
    avg_order_value = orders_df['Order_Amount'].mean()
    
    with col1:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">Total Users</div><div class="kpi-value">{total_users:,}</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">Total Revenue</div><div class="kpi-value">${total_revenue:,.2f}</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">Avg Order Value</div><div class="kpi-value">${avg_order_value:.2f}</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">Overall Churn Rate</div><div class="kpi-value">{churn_rate:.1f}%</div></div>', unsafe_allow_html=True)
        
    st.write("---")
    st.subheader("Recent Activity Data")
    st.dataframe(features_df.head(10), use_container_width=True)

# ==========================================
# PAGE 2: CUSTOMER SEGMENTS
# ==========================================
elif page == "Customer Segments":
    st.title("🎯 Customer Segmentation")
    st.markdown("K-Means clustering applied to Recency, Frequency, and Monetary (RFM) values.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("PCA Cluster Visualization")
        fig, ax = plt.subplots(figsize=(10, 6))
        # Ensure 'Segment' and PCA columns exist
        if 'PCA1' in segments_df.columns:
            sns.scatterplot(data=segments_df, x='PCA1', y='PCA2', hue='Segment', palette='Set1', s=60, alpha=0.8, ax=ax)
            ax.set_title("2D Projection of Customer Clusters")
            st.pyplot(fig)
        else:
            st.warning("PCA data not found in segmented_customers.csv")
            
    with col2:
        st.subheader("Segment Distribution")
        segment_counts = segments_df['Segment'].value_counts()
        st.bar_chart(segment_counts)
        
    st.write("---")
    st.subheader("Segment Analytics")
    agg_df = segments_df.groupby('Segment')[['Recency_Days', 'Frequency', 'Monetary']].mean().round(2)
    st.dataframe(agg_df, use_container_width=True)

# ==========================================
# PAGE 3: CHURN PREDICTION
# ==========================================
elif page == "Churn Prediction Engine":
    st.title("⚠️ Real-Time Churn Prediction")
    st.markdown("Select a user to analyze their predicted probability of churning within the next 90 days.")
    
    user_id = st.selectbox("Select User ID", features_df['User_ID'].unique())
    
    if user_id:
        user_data = features_df[features_df['User_ID'] == user_id].copy()
        
        # Prepare input matching the training features
        if 'Churn' in user_data.columns:
            user_data = user_data.drop(columns=['Churn'])
            
        input_data = user_data.drop(columns=['User_ID', 'Is_Converted', 'Recency_Days'], errors='ignore')
        
        # Predict
        try:
            scaled_input = scaler.transform(input_data)
            prob = churn_model.predict_proba(scaled_input)[0][1]
            prediction = "High Risk of Churn" if prob > 0.5 else "Safe (Loyal)"
            
            st.write("---")
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Prediction Result")
                color = "red" if prob > 0.5 else "green"
                st.markdown(f"<h3 style='color: {color};'>{prediction}</h3>", unsafe_allow_html=True)
                st.progress(float(prob))
                st.write(f"**Probability of Churn:** {prob:.1%}")
                
            with col2:
                st.subheader("User Profile")
                st.write(f"**Total Purchases (Frequency):** {user_data['Frequency'].values[0]:.0f}")
                st.write(f"**Total Spent (Monetary):** ${user_data['Monetary'].values[0]:.2f}")
                st.write(f"**Avg Session Duration:** {user_data['Avg_Session_Duration'].values[0]:.1f} mins")
                st.write(f"**Cart Abandonment Rate:** {user_data['Cart_Abandonment_Rate'].values[0]:.1%}")
        except Exception as e:
            st.error(f"Error making prediction: {e}")

# ==========================================
# PAGE 4: PRODUCT RECOMMENDATIONS
# ==========================================
elif page == "Product Recommendations":
    st.title("🎁 Personalized Product Recommendations")
    st.markdown("Powered by TruncatedSVD Collaborative Filtering and Category Affinity Fallback.")
    
    user_id = st.selectbox("Select User ID to generate recommendations", recs_df['User_ID'].unique())
    
    if user_id:
        st.write("---")
        user_recs = recs_df[recs_df['User_ID'] == user_id]
        
        if not user_recs.empty:
            method = user_recs['Method'].values[0]
            products = user_recs['Recommended_Products'].values[0].split(',')
            
            st.success(f"Algorithm Used: **{method}**")
            
            st.subheader(f"Top 5 Recommended Products for User {user_id}")
            cols = st.columns(5)
            for i, prod in enumerate(products):
                with cols[i]:
                    st.markdown(f"""
                        <div style="background-color: #262730; padding: 20px; border-radius: 10px; text-align: center; border: 1px solid #4CAF50;">
                            <h3>📦</h3>
                            <p style="font-weight: bold; font-size: 16px;">{prod}</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
            st.write("\n")
            with st.expander("View User's Purchase History"):
                history = orders_df[orders_df['User_ID'] == user_id][['Order_ID', 'Product_Category', 'Order_Amount']]
                if history.empty:
                    st.write("This is a new user with no purchase history. Recommendations are based on browsing affinity.")
                else:
                    st.dataframe(history, use_container_width=True)

# ==========================================
# PAGE 5: MODEL PERFORMANCE
# ==========================================
elif page == "Model Performance":
    st.title("📈 Machine Learning Performance")
    st.markdown("Evaluation metrics for the Random Forest Churn Prediction Model and SHAP Explainability.")
    
    tab1, tab2 = st.tabs(["Churn Model Metrics", "SHAP Explainability"])
    
    with tab1:
        st.subheader("Classification Evaluation")
        col1, col2 = st.columns(2)
        
        with col1:
            if os.path.exists('reports/churn/1_confusion_matrix.png'):
                st.image('reports/churn/1_confusion_matrix.png', caption="Confusion Matrix")
            if os.path.exists('reports/churn/3_precision_recall.png'):
                st.image('reports/churn/3_precision_recall.png', caption="Precision-Recall Curve")
                
        with col2:
            if os.path.exists('reports/churn/2_roc_curve.png'):
                st.image('reports/churn/2_roc_curve.png', caption="ROC Curve (AUC=0.79)")
            if os.path.exists('reports/churn/4_feature_importance.png'):
                st.image('reports/churn/4_feature_importance.png', caption="Global Feature Importance")
                
    with tab2:
        st.subheader("SHAP (SHapley Additive exPlanations)")
        if os.path.exists('reports/shap/1_shap_summary.png'):
            st.image('reports/shap/1_shap_summary.png', caption="SHAP Summary Plot")
        if os.path.exists('reports/shap/2_shap_importance.png'):
            st.image('reports/shap/2_shap_importance.png', caption="SHAP Feature Importance")
        if os.path.exists('reports/shap/3_shap_waterfall.png'):
            st.image('reports/shap/3_shap_waterfall.png', caption="SHAP Waterfall for Single Prediction")

st.sidebar.markdown("---")
st.sidebar.info("Developed for the AICTE ML Pipeline Project.")
