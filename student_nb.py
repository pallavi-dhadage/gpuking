# pip install pandas scikit-learn
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
df = pd.read_csv('naive_bayes_student_performance_dataset.csv')
for c in df.select_dtypes(include='object').columns:
    df[c] = LabelEncoder().fit_transform(df[c])
X = df.iloc[:, :-1]
y = df.iloc[:, -1]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
m = GaussianNB()
m.fit(X_tr, y_tr)
print("Accuracy:", m.score(X_te, y_te))
