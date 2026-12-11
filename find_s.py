# pip install pandas
import pandas as pd
df = pd.read_csv('enjoysports.csv')
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values
H = list(X[0])
for i in range(len(X)):
    if y[i] == 'Yes':
        for j in range(len(H)):
            if H[j] != X[i][j]:
                H[j] = '?'
print("Final Hypothesis:", H)
