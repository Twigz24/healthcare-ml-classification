import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, accuracy_score

dataset = load_breast_cancer()

X = dataset.data
y = dataset.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

probabilities = cross_val_predict(
    model, X_train, y_train,
    cv=cv, method="predict_proba"
)

malignant_probabilities = probabilities[:, 0]

results = []

for threshold in np.arange(0.10, 0.91, 0.05):
    predictions = np.where(
        malignant_probabilities >= threshold, 0, 1
    )

    tp, fn, fp, tn = confusion_matrix(
        y_train, predictions, labels=[0, 1]
    ).ravel()

    results.append({
        "Threshold": round(threshold, 2),
        "Accuracy": accuracy_score(y_train, predictions),
        "Sensitivity": tp / (tp + fn),
        "Specificity": tn / (tn + fp),
        "False Negatives": fn,
        "False Positives": fp
    })

df = pd.DataFrame(results)

print(df.to_string(index=False, float_format="%.4f"))
