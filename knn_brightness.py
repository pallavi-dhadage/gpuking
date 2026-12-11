# pip install pandas scikit-learn
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
data = pd.DataFrame({
    'Brightness': [40, 50, 60, 10, 70, 10, 80],
    'Saturation': [20, 50, 90, 25, 60, 25, 70],
    'Class': ['Red','Blue','Blue','Red','Blue','Red','Blue']
})
X = data[['Brightness','Saturation']]
y = data['Class']
m = KNeighborsClassifier(n_neighbors=3)
m.fit(X, y)
print("Prediction:", m.predict(pd.DataFrame({'Brightness':[35], 'Saturation':[20]})))
