KNN is algorithm where, based on current data, we trying classify new data point.

## Important 
1. KNN works well with low dimensional data
2. We didn't try to train anything in KNN, instead based on our current dataset we try to established, new data point class

## Alogirthm
1. We have a data <span title="We have a dataset with n featurs. These each features has x values and it's coresponding y label"> $D = \{(x_i, y_i)\}_{i=1}^{n}$ </span> with <span title="Each feature is real numbers set">$x_i\in \mathbb{R}^d$ </span> and labels <span title="Each label is assign to class"> $y_i\in \mathbb\{1,....,C\}$
2. For new given data point we calculate distance to exsitance data points using Minkowski distance.
Minkowski distance: <br>
$dist(x,z) = \left( \sum_{r=1}^d \lvert x_r - z_r \rvert^{p} \right)^{1/p}$

```python
def calculate_distance(vector1, vector2, p):
    """Minkowski distance calculation between two vectors"""
    distance = np.power(np.sum(np.abs(vector1 - vector2)**p),1/p)
    return distance
```

<br> $p = 1$ - Manhatan distance
<br> $p = 2$ - Euclidean distance

3. Sort distace by asceding order $d_1 \leq d_2 \leq \dots \leq d_n$
```python
    sorted_distances = sorted(distances, key=lambda dist: dist[1], reverse=False)

```
4. Select k minimum distances from calculate distance on given dataset $N_k(x) =\underset{S \subseteq D,\ |S|=k}{\operatorname{argmin}}\sum_{x_i \in S} d(x,x_i)$
```python
sorted_distances = sorted_distances[:self.k]
```
$S \subseteq D$ means that we have a new dataset with selected k elements that is a part of our primary dataset. <br>
$|S|=k$ means that we have $k$ elements in $S$ dataset

5. Classify new data point based of new dataset $S$ classes that appears most of the time in our subset $S$ by calculcated distances $d(x,x_i)$. In other words assign most occuring class in subset to new data point<br>
${\hat{y} = \underset{c \in C}{\operatorname{argmax}}\sum_{i \in N_k(x)} \mathbb{1}(y_i=c)}$