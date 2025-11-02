# Task 8: K-Means clustering demo and visualization (console outputs)
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

def run():
    X, y_true = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=0)
    kmeans = KMeans(n_clusters=4, random_state=42).fit(X)
    labels = kmeans.predict(X)
    print("Adjusted Rand Index (agreement with true labels):", adjusted_rand_score(y_true, labels))
    print("Silhouette score:", silhouette_score(X, labels))

if __name__ == "__main__":
    run()
