# pip install pandas scikit-learn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
df = pd.read_csv('CustomerPurchase.csv').dropna()
target_col = 'Purchased' if 'Purchased' in df.columns else df.columns[-1]
le_dict = {}
for c in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[c] = le.fit_transform(df[c])
    le_dict[c] = le
X = df.drop(target_col, axis=1)
y = df[target_col]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
m = RandomForestClassifier(n_estimators=100, random_state=42)
m.fit(X_tr, y_tr)
y_pred = m.predict(X_te)
print("Accuracy:", accuracy_score(y_te, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_te, y_pred))
print("Classification Report:\n", classification_report(y_te, y_pred))
test_data = pd.DataFrame([
    [26, "Female", 5000, 85, "Basic"],
    [38, "Male", 7000, 35, "Premium"],
    [32, "Female", 35000, 78, "Gold"],
    [48, "Male", 65000, 20, "Premium"],
    [23, "Male", 18000, 65, "Basic"]
], columns=["Age","Gender","Annual_Income","Spending_Score","Membership_Type"])
for c in test_data.select_dtypes(include='object').columns:
    test_data[c] = le_dict[c].transform(test_data[c])
print("New Predictions:", m.predict(test_data))
