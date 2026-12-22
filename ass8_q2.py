
# Import libraries
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

data = pd.read_csv("Mall_Customer_Segmentation_Dataset.csv")

print(data.head())

X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# Remove missing values
X = X.dropna()

# Calculate Silhouette Score
for k in [2, 3, 4, 5]:

    model = KMeans(n_clusters=k, random_state=42, n_init=10)

    clusters = model.fit_predict(X)

    score = silhouette_score(X, clusters)

    print("K =", k, "Silhouette Score =", round(score, 4))

#  Find best K
scores = []

for k in [2, 3, 4, 5]:

    model = KMeans(n_clusters=k, random_state=42, n_init=10)

    clusters = model.fit_predict(X)

    score = silhouette_score(X, clusters)

    scores.append(score)

best_k = [2, 3, 4, 5][scores.index(max(scores))]

print("\nBest K value:", best_k)
print("Highest Silhouette Score:", round(max(scores), 4))
