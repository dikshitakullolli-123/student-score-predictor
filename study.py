import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

import matplotlib.pyplot as plt

# ---- Create dataset (you can replace with real CSV later) ----
data = {
    'StudyHours': [1, 2, 3, 4, 5, 6, 7, 8],
    'SleepHours': [8, 7, 6, 6, 5, 5, 4, 4],
    'PracticeTests': [1, 1, 2, 2, 3, 3, 4, 5],
    'Score': [35, 40, 50, 55, 65, 70, 80, 90]
}

df = pd.DataFrame(data)

# ---- Features and Target ----
X = df[['StudyHours', 'SleepHours', 'PracticeTests']]
y = df['Score']

# ---- Split Data ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---- Train Model ----
model = LinearRegression()
model.fit(X_train, y_train)

import joblib
joblib.dump(model,"pkl")

# ---- Prediction ----
y_pred = model.predict(X_test)

# ---- Evaluation ----
mse = mean_squared_error(y_test, y_pred)
print("Mean Squared Error:", mse)

# ---- Try your own input ----
# Format: [StudyHours, SleepHours, PracticeTests]
sample = pd.DataFrame([[6,6,3]],columns=['StudyHours','SleepHours','PracticeTests'])

predicted_score = model.predict(sample)
print("Predicted Score:", predicted_score[0])

# ---- Visualization ----
plt.scatter(df['StudyHours'], df['Score'])
plt.xlabel("Study Hours")
plt.ylabel("Score")
plt.title("Study vs Score")
plt.savefig("graph.png")
plt.show()