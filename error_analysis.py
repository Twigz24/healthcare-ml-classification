import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

dataset = load_breast_cancer()

X = pd.DataFrame(dataset.data, columns=dataset.feature_names)
y = pd.Series(dataset.target)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

probabilities = cross_val_predict(
    model, X_train, y_train,
    cv=cv, method="predict_proba"
)

malignant_probabilities = probabilities[:, 0]

threshold = 0.30

predictions = np.where(
    malignant_probabilities >= threshold, 0, 1
)

results = X_train.copy()
results["Actual"] = y_train
results["Predicted"] = predictions
results["Malignant Probability"] = malignant_probabilities

false_negatives = results[
    (results["Actual"] == 0) &
    (results["Predicted"] == 1)
]

print("False negative samples:", len(false_negatives))

print("\nMalignant probabilities:")
print(false_negatives["Malignant Probability"])

features = [
    "worst texture",
    "radius error",
    "worst concave points",
    "worst area",
    "worst radius"
]

comparison = pd.DataFrame({
    "False Negatives": false_negatives[features].mean(),
    "All Malignant": results[results["Actual"] == 0][features].mean(),
    "All Benign": results[results["Actual"] == 1][features].mean()
})

print("\nFeature comparison:")
print(comparison.round(4))
