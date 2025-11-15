import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score
from sklearn.impute import KNNImputer
import seaborn as sns
import matplotlib.pyplot as plt

data = pd.read_csv("./dataset/pima-indian-diabetes.csv")

cols_with_zero = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

# Replace 0 with NaN
data[cols_with_zero] = data[cols_with_zero].replace(0, np.nan)

# Fill missing values with KNN imputer
imputer = KNNImputer(n_neighbors=5)
data[cols_with_zero] = imputer.fit_transform(data[cols_with_zero])


pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

# Print top 5 row in dataset
print(data.head())

X = data.drop('Outcome', axis=1)
y = data['Outcome']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = GaussianNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', xticklabels=['Predicted: No', 'Predicted: Yes'],
yticklabels=['Actual: No', 'Actual: Yes'])
plt.title("Confusion Matrix - Diabetes Prediction (Naive Bayes)")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()

print(classification_report(y_test, y_pred))

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)


print(f"Accuracy: {accuracy:.2f}")
print(f"Precision: {precision:.2f}")
print(f"Recall: {recall:.2f}")
print(f"F1-score: {f1:.2f}")
