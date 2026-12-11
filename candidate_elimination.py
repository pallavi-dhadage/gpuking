# pip install pandas
import pandas as pd
df = pd.read_csv('enjoysports.csv')
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values
n = X.shape[1]
def covers(h, x):
    return all(h[i] == '?' or h[i] == x[i] for i in range(len(h)))
S = ['0'] * n
G = [['?'] * n]
for i in range(len(X)):
    x = X[i]
    if y[i] == 'Yes':
        for j in range(n):
            if S[j] == '0':
                S[j] = x[j]
            elif S[j] != x[j]:
                S[j] = '?'
        G = [g for g in G if covers(g, x)]
    else:
        if covers(S, x):
            S = ['?'] * n
        new_G = []
        for g in G:
            if not covers(g, x):
                new_G.append(g)
            else:
                for j in range(n):
                    if g[j] == '?':
                        for val in set(X[:, j]):
                            if val != x[j]:
                                ng = list(g)
                                ng[j] = val
                                new_G.append(ng)
        G = new_G
print("S:", S)
print("G:", G)
