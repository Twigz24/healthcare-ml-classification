from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd

# Load dataset
dataset = load_breast_cancer()

X = dataset.data
y = dataset.target

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create machine learning pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train the model
model.fit(X_train, y_train)

# Generate predictions
y_pred = model.predict(X_test)

# Evaluate performance
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nModel accuracy:")
print(f"{accuracy_score(y_test, y_pred):.2%}")

print("\nClassification report:")
print(classification_report(
    y_test, y_pred,
    target_names=dataset.target_names
))

print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred))

coefficients = model.named_steps["classifier"].coef_[0]

feature_weights = pd.DataFrame({
    "Feature": dataset.feature_names,
    "Coefficient": coefficients
})

feature_weights["Importance"] = feature_weights["Coefficient"].abs()

print("\nFeature coefficients:")
print(feature_weights.sort_values("Importance", ascending=False))