# Naive Bayes Classifier for Heart Disease Prediction
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB

# Load dataset (replace with your uploaded file path)
data = pd.read_csv("./dataset/heart-disease.csv")

# Show dataset
print("Dataset Preview:\n", data.head(10))

# Encode categorical columns into numbers
label_encoders = {}
for col in data.columns:
    if data[col].dtype == 'object':   # If column is categorical
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])
        label_encoders[col] = le

print("\nEncoded Dataset:\n", data.head(10))
print("\nLabel Encoders:", label_encoders)

# Separate features (X) and target (y)
X = data.drop("Heart Disease", axis=1)
y = data["Heart Disease"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Naive Bayes Model (CategoricalNB is suitable for categorical data)
model = CategoricalNB()
model.fit(X_train, y_train)

# Test Accuracy
accuracy = model.score(X_test, y_test)
print(f"\nModel Accuracy: {accuracy:.2f}")

# Your test case
test_input = {
    "High Blood Pressure": "No",
    "Diabetes": "No",
    "Physical Exercise": "Yes",
    "Smoking": "Frequent"
}

# Convert input into encoded form
test_df = pd.DataFrame([test_input])
for col in test_df.columns:
    le = label_encoders[col]
    test_df[col] = le.transform(test_df[col])

# Predict
prediction = model.predict(test_df)[0]

# Decode prediction back to original label
predicted_label = label_encoders["Heart Disease"].inverse_transform([prediction])[0]

print("\nTest Input:", test_input)
print("\nPredicted Heart Disease:", predicted_label)
