# pip install pandas tensorflow scikit-learn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
df = pd.read_csv('diabetes.csv')
X = df.drop('Outcome', axis=1).values
y = df['Outcome'].values
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
sc = StandardScaler()
X_tr = sc.fit_transform(X_tr)
X_te = sc.transform(X_te)
for lr in [0.001, 0.01]:
    for ep in [20, 50]:
        m = Sequential([
            Dense(16, activation='relu', input_shape=(X_tr.shape[1],)),
            Dense(8, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        m.compile(optimizer=Adam(learning_rate=lr), loss='binary_crossentropy', metrics=['accuracy'])
        m.fit(X_tr, y_tr, epochs=ep, batch_size=16, verbose=0)
        loss, acc = m.evaluate(X_te, y_te, verbose=0)
        print(f"lr={lr}, epochs={ep}, acc={acc:.4f}")
