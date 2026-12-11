# pip install pandas
import pandas as pd
df = pd.read_csv('enjoysports.csv')
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values
H = ['0'] * X.shape[1]
for i in range(len(X)):
    if str(y[i]).strip().lower() == 'yes':
        for j in range(len(H)):
            if H[j] == '0':
                H[j] = X[i][j]
            elif H[j] != X[i][j]:
                H[j] = '?'
print("Final Hypothesis:", H)
