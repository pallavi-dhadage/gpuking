# pip install pandas scikit-learn
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
df = pd.read_csv('StudentResult.csv').dropna()
target_col = 'Result' if 'Result' in df.columns else df.columns[-1]
X = df[['Study_Hours','Sleep_Hours']]
y = df[target_col]
m = KNeighborsClassifier(n_neighbors=3)
m.fit(X, y)
test = pd.DataFrame({
    'Study_Hours': [5, 8, 2, 7],
    'Sleep_Hours': [6, 8, 5, 7]
})
print(m.predict(test))
