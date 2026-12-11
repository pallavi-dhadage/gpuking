# pip install pandas scikit-learn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
df = pd.read_csv('RF_MentalHealthdata.csv')
for c in df.select_dtypes(include='object').columns:
    df[c] = LabelEncoder().fit_transform(df[c])
X = df.iloc[:, :-1]
y = df.iloc[:, -1]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
m = RandomForestClassifier(n_estimators=100, random_state=42)
m.fit(X_tr, y_tr)
print("Accuracy:", accuracy_score(y_te, m.predict(X_te)))
