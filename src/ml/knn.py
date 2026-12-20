# Minkowski distance distance bewteen two points by polynomial
import numpy as np
from collections import Counter

def calculate_distance(vector1, vector2, p):
    """Minkowski distance calculation between two vectors"""
    distance = np.power(np.sum(np.abs(vector1 - vector2)**p),1/p)
    return distance

class KNN:
    def __init__(self, k, data, labels):
        self.k = k
        self.data = data
        self.labels = labels

    def predict(self, point):
        # Calculate distances between prediction point and existence points
        distances = []
        for idx, data_point in enumerate(self.data):
            distance = calculate_distance(point, data_point, 2)
            distances.append((idx,float(distance), self.labels[idx]))

        # Sort by distance in ascending order
        sorted_distances = sorted(distances, key=lambda dist: dist[1], reverse=False)

        # Select k shortest distances from all data points
        sorted_distances = sorted_distances[:self.k]

        # Select labels from k data points
        classes = [x[2] for x in sorted_distances]

        # Count and get most frequent label
        counter = Counter(classes)
        max_counter_value = max(counter, key=counter.get)
        label = max_counter_value

        return label



