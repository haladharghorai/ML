
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans

data = pd.read_csv("Mall_Customer_Segmentation_Dataset.csv")

print(data.head())

X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

#Remove missing values
X = X.dropna()

print("\nMissing values after cleaning:")
print(X.isnull().sum())

# Find Inertia
inertia = []

for k in range(1, 11):

    model = KMeans(n_clusters=k, random_state=42, n_init=10)

    model.fit(X)

    inertia.append(model.inertia_)

#Elbow Curve
plt.figure(figsize=(7, 5))

plt.plot(range(1, 11), inertia, marker='o')

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method")

plt.grid()
plt.show()

#Apply K-Means with 3 clusters
model = KMeans(n_clusters=3, random_state=42, n_init=10)

clusters = model.fit_predict(X)

#Get Centroids
centroids = model.cluster_centers_

# Cluster Scatter Plot
plt.figure(figsize=(8, 5))

plt.scatter(
    X['Annual Income (k$)'],
    X['Spending Score (1-100)'],
    c=clusters,
    cmap='rainbow'
)

plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    color='red',
    marker='X',
    s=200,
    label='Centroids'
)

plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Mall Customer Segmentation")

plt.legend()
plt.grid()
plt.show()

#Display results
data = data.loc[X.index].copy()
data['Cluster'] = clusters

print("\nCustomer Data with Clusters:")
print(data.head())

print("\nNumber of Customers in Each Cluster:")
print(data['Cluster'].value_counts())


