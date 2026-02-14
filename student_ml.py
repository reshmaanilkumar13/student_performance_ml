import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Dataset
data = {
    "study_hours": [2, 5, 1, 7, 3, 8, 2, 6],
    "attendance": [60, 85, 50, 90, 70, 95, 65, 88],
    "previous_marks": [40, 75, 35, 85, 55, 92, 48, 80],
    "result": [0, 1, 0, 1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

# Features and Target
X = df[["study_hours", "attendance", "previous_marks"]]
y = df["result"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)
import joblib

joblib.dump(model, "student_model.pkl")

print("Model saved successfully!")
import pandas as pd

importance = model.coef_[0]
features = ["study_hours", "attendance", "previous_marks"]

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

importance_df.to_csv("importance.csv", index=False)
print("Feature importance saved!")

