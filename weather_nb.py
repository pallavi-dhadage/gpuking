# pip install pandas scikit-learn
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import CategoricalNB
from sklearn.model_selection import train_test_split
df = pd.read_csv('Weather.csv')
for c in df.columns:
    df[c] = LabelEncoder().fit_transform(df[c])
X = df.iloc[:, :-1]
y = df.iloc[:, -1]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
m = CategoricalNB()
m.fit(X_tr, y_tr)
print("Accuracy:", m.score(X_te, y_te))
print("Predictions:", m.predict(X_te))
print("Posterior Probabilities:", m.predict_proba(X_te))
