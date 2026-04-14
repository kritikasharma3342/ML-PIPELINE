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

# Feature Engineering
df['Age_Salary_Ratio'] = df['Age'] / df['Salary']

# Train-test split
from sklearn.model_selection import train_test_split

X = df[['Age', 'Salary', 'Age_Salary_Ratio']]
y = df['Purchased']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier()
model.fit(X_train, y_train)

from sklearn.metrics import accuracy_score
print("Accuracy:", accuracy_score(y_test, model.predict(X_test)))

