import pandas as pd
from sklearn.linear_model import LinearRegression

# Load the dataset
student_scores = pd.read_csv("student_scores.csv")

# Select input and output
X = student_scores[["Hours"]]
y = student_scores["Scores"]

# Train the model
model = LinearRegression()
model.fit(X, y)

# Get study hours from user
hours = float(input("Enter the number of study hours: "))

# Predict score
predicted_score = model.predict([[hours]])

print("Predicted Score:", round(predicted_score[0], 2))