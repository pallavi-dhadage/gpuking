# pip install pandas scikit-learn
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
df = pd.read_csv('multinomial_naive_bayes_text_dataset for slip.csv')
X = df['text']
y = df['label']
cv = CountVectorizer()
Xv = cv.fit_transform(X)
X_tr, X_te, y_tr, y_te = train_test_split(Xv, y, test_size=0.2, random_state=42)
model = MultinomialNB()
model.fit(X_tr, y_tr)
print("Accuracy:", model.score(X_te, y_te))
print(model.predict(cv.transform(["AI and technology growth"])))
