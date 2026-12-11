# pip install pandas scikit-learn
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
data = pd.DataFrame({
    'BMI': [33.6, 26.6, 23.4, 43.1, 35.3, 35.9, 36.7, 25.7, 23.3, 31.0],
    'Age': [50, 30, 40, 67, 23, 67, 45, 46, 29, 56],
    'Sugar': [1, 0, 0, 0, 1, 1, 1, 0, 0, 1]
})
X = data[['BMI','Age']]
y = data['Sugar']
m = KNeighborsClassifier(n_neighbors=3)
m.fit(X, y)
print("Prediction:", m.predict(pd.DataFrame({'BMI':[35.0], 'Age':[40]})))
