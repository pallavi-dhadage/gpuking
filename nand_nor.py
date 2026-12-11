# pip install numpy
import numpy as np
def train(X, y):
    w = np.random.rand(2)
    b = np.random.rand()
    for _ in range(100):
        for i in range(len(X)):
            pred = int(X[i] @ w + b >= 0)
            err = y[i] - pred
            w += 0.1 * err * X[i]
            b += 0.1 * err
    return w, b
X = np.array([[0,0],[0,1],[1,0],[1,1]])
ynand = np.array([1,1,1,0])
ynor = np.array([1,0,0,0])
wn, bn = train(X, ynand)
wo, bo = train(X, ynor)
print("NAND:")
for i in range(len(X)):
    print(X[i], "->", int(X[i] @ wn + bn >= 0))
print("NOR:")
for i in range(len(X)):
    print(X[i], "->", int(X[i] @ wo + bo >= 0))
