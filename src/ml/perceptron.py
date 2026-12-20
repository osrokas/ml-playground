import random
import numpy as np
import time


class Perceptron:
    def __init__(self, data, labels):
        
        self.data = data
        self.labels = labels

        # self.w = np.zeros(2)
        self.w = np.array([random.randint(-100, 100), random.randint(-100,100)])
        self.b = 0

    def fit(self):
        epochs = 0
        while True:
            m = 0
            for x, y in zip(self.data, self.labels):
                wTx_ = np.dot(self.w, x) + self.b
                ywTx = y * wTx_
                if ywTx <= 0:
                    self.w = self.w + y * x
                    self.b = self.b + y
                    m+=1
                else:
                    continue
            print(f"Misclassified data points {m}")
            print(f"Weights vector {self.w}")
            time.sleep(0.1)
            epochs+=1
            if m == 0:
                break
            else:
                continue
            
        return epochs, self.w, self.b

    def predict(self, x):
        print(x)
        print(self.w)
        score = np.dot(self.w, x)
        if score >= 0:
            return 1
        else:
            return -1

                
X = np.array([
    [1, 1],
    [2, 1],
    [1, 2],
    [10, 10],
    [15, 12],
    [12, 11]
])

y = np.array([-1, -1, -1, 1, 1, 1])

model = Perceptron(X, y)

iterations, w, b = model.fit()
print(f"Total iterations: {iterations}")
print(f"{w},   {b}")

_x = np.array([
    0, 1
])

_y = model.predict(_x)
print(_y)