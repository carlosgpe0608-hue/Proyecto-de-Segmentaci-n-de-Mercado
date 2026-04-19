import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load dataset
# Replace 'your_dataset.csv' with your actual dataset file
# data = pd.read_csv('your_dataset.csv')

# For demonstration, let's create a sample dataset
np.random.seed(42)
X = np.random.rand(100, 2) * 100

def kmeans_segmentation(data, n_clusters):
    # Standardize the data
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)

    # Apply K-Means clustering
    kmeans = KMeans(n_clusters=n_clusters)
    kmeans.fit(data_scaled)
    return kmeans.labels_, kmeans.cluster_centers_

# Use the function
# Replace 'X' with your actual data
n_clusters = 3
labels, centers = kmeans_segmentation(X, n_clusters)

# Plotting the results
plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=50)
plt.scatter(centers[:, 0], centers[:, 1], c='red', s=200, marker='X')
plt.title('K-Means Clustering for Market Segmentation')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.grid()
plt.show()