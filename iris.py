# pip install tensorflow scikit-learn
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
X, y = load_iris(return_X_y=True)
y = to_categorical(y, 3)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
sc = StandardScaler()
X_tr = sc.fit_transform(X_tr)
X_te = sc.transform(X_te)
for lr in [0.001, 0.01, 0.1]:
    for ep in [20, 50]:
        m = Sequential([
            Dense(16, activation='relu', input_shape=(4,)),
            Dense(8, activation='relu'),
            Dense(3, activation='softmax')
        ])
        m.compile(optimizer=Adam(learning_rate=lr), loss='categorical_crossentropy', metrics=['accuracy'])
        m.fit(X_tr, y_tr, epochs=ep, batch_size=8, verbose=0)
        loss, acc = m.evaluate(X_te, y_te, verbose=0)
        print(f"lr={lr}, epochs={ep}, acc={acc:.4f}")
