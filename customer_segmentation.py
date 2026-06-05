import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns # type: ignore
import os

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Current Folder
print("Current Working Directory:")
print(os.getcwd())

# Load Dataset
df = pd.read_csv("Mall_Customers.csv")

print("\nDataset Shape:", df.shape)
print(df.head())

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Select Features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Scale Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow Method
wcss = []

for i in range(1, 11):
    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.grid(True)
plt.show()

# K-Means Clustering
kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

df['Cluster'] = kmeans.fit_predict(X_scaled)

# Cluster Visualization
plt.figure(figsize=(8, 6))

sns.scatterplot(
    data=df,
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='Cluster',
    palette='Set1',
    s=100
)

plt.title('Customer Segmentation')
plt.show()

# Cluster Summary
print("\nCluster Summary:")
print(df.groupby('Cluster').mean(numeric_only=True))

# Save Output File in Current Folder
output_file = "customer_segments.csv"
df.to_csv(output_file, index=False)

print(f"\nFile saved successfully as: {output_file}")