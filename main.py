import pandas as pd
import numpy as np

# Create synthetic dataset
np.random.seed(42)

data = {
    "Age": np.random.randint(18, 60, 100),
    "Salary": np.random.randint(20000, 100000, 100),
    "Purchased": np.random.randint(0, 2, 100)
}

df = pd.DataFrame(data)

print(df.head())
print(df.info())
print(df.describe())

df['Salary'] = df['Salary'].fillna(df['Salary'].median())
import matplotlib.pyplot as plt
df['Age'].hist()
plt.show()

df['High_Salary'] = (df['Salary'] > 50000).astype(int)