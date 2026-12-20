# KNN

KNN is an algorithm that classifies a new data point based on the data we already have.

## Important

1. KNN works well with low-dimensional data.
2. There is no training step. We classify a new data point directly from the existing dataset.

## Algorithm

1. We have a dataset
   <span title="A dataset with n examples. Each example has a feature vector x and its corresponding label y">$D = \{(x_i, y_i)\}_{i=1}^{n}$</span>
   with <span title="Each feature vector is a d-dimensional vector of real numbers">$x_i \in \mathbb{R}^d$</span>
   and labels <span title="Each label is assigned to one of C classes">$y_i \in \{1, \dots, C\}$</span>.

    In this case we have dataset with 8 points and two classess A and B
   <iframe src="../assets/knn_data.html" width="100%" height="480" frameborder="0"></iframe>

2. For a new data point, calculate the distance to the existing data points using the Minkowski distance:

    $$
    \text{dist}(x, z) = \left( \sum_{r=1}^{d} \lvert x_r - z_r \rvert^{p} \right)^{1/p}
    $$

    ```python
    def calculate_distance(vector1, vector2, p):
        """Minkowski distance calculation between two vectors"""
        distance = np.power(np.sum(np.abs(vector1 - vector2)**p), 1/p)
        return distance
    ```

    - $p = 1$: Manhattan distance
    - $p = 2$: Euclidean distance

    Adding new data point
   <iframe src="../assets/knn_data_new_point.html" width="100%" height="480" frameborder="0"></iframe>

3. Sort the distances in ascending order: $d_1 \leq d_2 \leq \dots \leq d_n$

    ```python
    sorted_distances = sorted(distances, key=lambda dist: dist[1], reverse=False)
    ```

4. Select the $k$ smallest distances:

    $$
    N_k(x) = \underset{S \subseteq D,\ |S|=k}{\operatorname{argmin}} \sum_{x_i \in S} d(x, x_i)
    $$

    ```python
    sorted_distances = sorted_distances[:self.k]
    ```

    - $S \subseteq D$: $S$ is a subset of the original dataset $D$.
    - $|S| = k$: the subset $S$ contains exactly $k$ points.

5. Classify the new data point by the class that occurs most often among the $k$ selected neighbors:

    $$
    \hat{y} = \underset{c \in C}{\operatorname{argmax}} \sum_{i \in N_k(x)} \mathbb{1}(y_i = c)
    $$

    ```python
    # Select labels from k data points
    classes = [x[2] for x in sorted_distances]

    # Count and get most frequent label
    counter = Counter(classes)
    max_counter_value = max(counter, key=counter.get)
    label = max_counter_value
    ```

