import random
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np


# K-Means Clustering Implementation
class KMeans:
    def __init__(self, k: int = 3, max_iters: int = 100):
        self.k = k  # Number of clusters
        self.max_iters = max_iters  # Max iterations to converge
        self.centroids = []  # Cluster centroids
        self.labels = []  # Labels for data points

    def fit(self, data: np.ndarray, initial_centroids=None):
        """
        Fits K-Means to the provided data.
        """
        data = np.asarray(data, dtype=float)

        if initial_centroids is not None:
            self.centroids = [list(c) for c in initial_centroids]
        else:
            idx = random.sample(range(len(data)), self.k)
            self.centroids = [data[i].tolist() for i in idx]

        for _ in range(self.max_iters):
            self.labels = [self.get_cluster_label(point) for point in data]
            new_centroids = []
            for i in range(self.k):
                members = data[np.array(self.labels) == i]
                if len(members) == 0:
                    new_centroids.append(data[random.randrange(len(data))].tolist())
                else:
                    new_centroids.append(self.compute_centroid(members))
            if np.allclose(new_centroids, self.centroids):
                self.centroids = new_centroids
                break
            self.centroids = new_centroids

        # Assign final labels
        self.labels = [self.get_cluster_label(point) for point in data]

    def predict(self, point: Sequence[float]):
        """
        Predicts the cluster label for a given point.
        """
        return self.get_cluster_label(point)

    def get_cluster_label(self, point: Sequence[float]):
        """
        Helper function to determine a cluster label.
        """
        distances = [self.euclidean_distance(point, c) for c in self.centroids]
        return distances.index(min(distances))

    @staticmethod
    def euclidean_distance(point1: Sequence[float], point2: Sequence[float]):
        """
        Computes Euclidean distance between two points.
        """
        return np.sqrt(sum((x - y) ** 2 for x, y in zip(point1, point2)))

    @staticmethod
    def compute_centroid(cluster: np.ndarray):
        """
        Computes the centroid of a cluster.
        """

        return np.mean(cluster, axis=0).tolist()


# Visualization function
def plot_clusters(data, labels, centroids):
    """
    Visualizes clustered data points.
    """
    data = np.array(data)
    labels = np.array(labels)
    centroids = np.array(centroids)

    plt.figure(figsize=(8, 6))
    for i in range(len(centroids)):
        plt.scatter(
            data[labels == i, 0], data[labels == i, 1], label=f"Cluster {i + 1}"
        )
    plt.scatter(
        centroids[:, 0], centroids[:, 1], c="red", marker="X", s=200, label="Centroids"
    )
    plt.title("K-Means Clustering")
    plt.xlabel("Annual Income ($1000)")
    plt.ylabel("Spending Score")
    plt.legend()
    plt.show()


# Main Execution
if __name__ == "__main__":
    # Input Data
    data = [
        [15, 39],
        [15, 81],
        [16, 6],
        [16, 77],
        [17, 40],
        [18, 6],
        [18, 94],
        [19, 3],
        [19, 72],
        [20, 44],
    ]

    # Step 1: Train K-Means
    kmeans = KMeans(k=3)
    kmeans.fit(data)

    # Step 2: Visualize Results
    print("Centroids:", kmeans.centroids)
    print("Labels:", kmeans.labels)
    plot_clusters(data, np.array(kmeans.labels), kmeans.centroids)
