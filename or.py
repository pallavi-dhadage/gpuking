# pip install numpy
import numpy as np
X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0,1,1,1])
w = np.random.rand(2)
b = np.random.rand()
lr = 0.1
for _ in range(100):
    for i in range(len(X)):
        pred = int(X[i] @ w + b >= 0)
        err = y[i] - pred
        w += lr * err * X[i]
        b += lr * err
for i in range(len(X)):
    print(X[i], "->", int(X[i] @ w + b >= 0))
