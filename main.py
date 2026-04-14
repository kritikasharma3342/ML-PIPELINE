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

# Add some missing values artificially
df.loc[0:5, 'Age'] = np.nan

# Handle missing values
df['Age'] = df['Age'].fillna(df['Age'].mean())

import matplotlib.pyplot as plt

df['Purchased'].value_counts().plot(kind='bar')
plt.show()

# Create new feature
df['Age_Salary_Ratio'] = df['Age'] / df['Salary']

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

X = df[['Age', 'Salary', 'Age_Salary_Ratio']]
y = df['Purchased']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LogisticRegression()
model.fit(X_train, y_train)

from sklearn.metrics import accuracy_score

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))