import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import os

print("--- Starting Customer Segmentation ---")

# Setup plotting and directories
plt.style.use('dark_background')
os.makedirs('reports/segmentation', exist_ok=True)

# 1. Load Features
try:
    df = pd.read_csv('data/features.csv')
except FileNotFoundError:
    print("Error: features.csv not found.")
    exit()

# Extract RFM features
rfm_data = df[['Recency_Days', 'Frequency', 'Monetary']].copy()

# Scale features
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm_data)

# ==========================================
# 2. Optimal Clusters (Elbow & Silhouette)
# ==========================================
print("Evaluating optimal number of clusters...")
wcss = []
silhouette_scores = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(rfm_scaled)
    wcss.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(rfm_scaled, kmeans.labels_))

# Plot Elbow and Silhouette
fig, ax1 = plt.subplots(figsize=(10, 6))

color = 'tab:cyan'
ax1.set_xlabel('Number of Clusters (k)')
ax1.set_ylabel('WCSS (Elbow)', color=color)
ax1.plot(K_range, wcss, marker='o', color=color, linewidth=2)
ax1.tick_params(axis='y', labelcolor=color)

ax2 = ax1.twinx()
color = 'tab:pink'
ax2.set_ylabel('Silhouette Score', color=color)
ax2.plot(K_range, silhouette_scores, marker='s', color=color, linewidth=2)
ax2.tick_params(axis='y', labelcolor=color)

plt.title('Optimal k: Elbow Method & Silhouette Score')
fig.tight_layout()
plt.savefig('reports/segmentation/1_elbow_silhouette.png')
plt.close()

# ==========================================
# 3. K-Means Clustering (k=4)
# ==========================================
# The user specifically requested labels: Champions, Loyal, At-Risk, and Lost (which implies 4 clusters)
optimal_k = 4
print(f"Applying KMeans clustering with k={optimal_k}...")

kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(rfm_scaled)

# Determine Segment Labels based on centroids
# Champions: Lowest Recency, Highest Frequency/Monetary
# Loyal: Low/Med Recency, High Frequency
# At-Risk: High Recency, High/Med Frequency/Monetary
# Lost: Highest Recency, Lowest Frequency/Monetary
centroids = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_), columns=['Recency_Days', 'Frequency', 'Monetary'])
centroids['Cluster'] = centroids.index

# Sort clusters logically by "value" (Monetary + Frequency - Recency) to assign labels automatically
centroids['RFM_Score'] = centroids['Monetary'] + centroids['Frequency'] * 10 - centroids['Recency_Days'] * 0.1
centroids_sorted = centroids.sort_values(by='RFM_Score', ascending=False)

labels_map = {
    centroids_sorted.index[0]: 'Champions',
    centroids_sorted.index[1]: 'Loyal',
    centroids_sorted.index[2]: 'At-Risk',
    centroids_sorted.index[3]: 'Lost'
}

df['Segment'] = df['Cluster'].map(labels_map)

# Print cluster summary
segment_summary = df.groupby('Segment')[['Recency_Days', 'Frequency', 'Monetary']].mean().round(2)
segment_summary['Count'] = df.groupby('Segment').size()
print("\nSegment Summary:")
print(segment_summary)

# ==========================================
# 4. Visualize Clusters with PCA
# ==========================================
print("\nPerforming PCA for 2D visualization...")
pca = PCA(n_components=2)
pca_components = pca.fit_transform(rfm_scaled)

df['PCA1'] = pca_components[:, 0]
df['PCA2'] = pca_components[:, 1]

plt.figure(figsize=(10, 8))
sns.scatterplot(data=df, x='PCA1', y='PCA2', hue='Segment', palette='Set1', alpha=0.7, s=50)
plt.title('Customer Segments Visualized in 2D (PCA)')
plt.xlabel(f'PCA 1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
plt.ylabel(f'PCA 2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
plt.legend(title='Segment', loc='best')
plt.tight_layout()
plt.savefig('reports/segmentation/2_pca_clusters.png')
plt.close()

# Plot Segment Sizes
plt.figure(figsize=(8, 6))
sns.countplot(data=df, x='Segment', palette='Set1', order=['Champions', 'Loyal', 'At-Risk', 'Lost'])
plt.title('Number of Customers per Segment')
plt.ylabel('Customer Count')
plt.tight_layout()
plt.savefig('reports/segmentation/3_segment_distribution.png')
plt.close()

# ==========================================
# 5. Save Output
# ==========================================
df.to_csv('data/segmented_customers.csv', index=False)
print("--- Segmentation Complete! Results saved to 'data/segmented_customers.csv' ---")
