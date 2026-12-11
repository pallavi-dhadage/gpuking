# pip install scikit-learn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
m = KNeighborsClassifier(n_neighbors=3)
m.fit(X_tr, y_tr)
print("Accuracy:", accuracy_score(y_te, m.predict(X_te)))
