# Minkowski distance distance bewteen two points by polynomial
import numpy as np
from collections import Counter

def calculate_distance(vector1, vector2, p):
    distance = np.power(np.sum(np.abs(vector1 - vector2)**p),1/p)
    return distance

class KNN:
    def __init__(self, k, data, labels):
        self.k = k
        self.data = data
        self.labels = labels

    def predict(self, point):
        distances = []
        for idx, data_point in enumerate(self.data):
            distance = calculate_distance(point, data_point, 2)
            distances.append((idx,float(distance), self.labels[idx]))
        print(distances)
        # Following PSEUDO
        # 1. sort by desc values by distance

        sorted_distances = sorted(distances, key=lambda dist: dist[1], reverse=False)
        print(sorted_distances)

        # 2. get top k distances
        sorted_distances = sorted_distances[:self.k]
        print(sorted_distances)
        classes = [x[2] for x in sorted_distances]
        # 3. top most nearest label
        counter = Counter(classes)

        max_counter_value = max(counter, key=counter.get)

        label = max_counter_value
        print(label)
        return label


point1 = np.array([0, 0])
point2 = np.array([0, 0])
point3 = np.array([0, 0])
point4 = np.array([3, 4])
point5 = np.array([5, 6])
point6 = np.array([5, 6])
point7 = np.array([5, 6])
point8 = np.array([5, 6])

data = [point1, point2, point3, point4, point5, point6, point7, point8]
labels = ['A', 'A', 'A', 'A', 'B', 'B', 'B', 'B']

knn_classifier = KNN(3, data, labels)

knn_classifier.predict(np.array([0, 1]))


