import pandas as pd

from sklearn.svm import SVC
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_predict
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score
)

# Load the dataset
data = load_breast_cancer()

X = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

y = data.target

# Separate training and test data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Use identical cross-validation splits
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Define our two learning algorithms
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ),
    
    "Support Vector Machine": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            random_state=42
        ))
    ])
}

results = []

for name, model in models.items():

    # Generate out-of-fold probabilities
    probabilities = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba"
    )

    # Class 0 represents malignant
    malignant_probability = probabilities[:, 0]
# Identify false negatives at the 30% threshold
    false_negative_mask = (
        (y_train == 0) &
        (malignant_probability < 0.30)
    )

    false_negatives = pd.DataFrame({
        "Sample": X_train.index[false_negative_mask],
        "Malignant Probability":
            malignant_probability[false_negative_mask]
    })

    print(f"\n{name} - False Negative Samples")
    print(false_negatives.to_string(index=False))
    # Compare both decision thresholds
    for threshold in [0.50, 0.30]:

        predictions = (
            malignant_probability < threshold
        ).astype(int)

        tp, fn, fp, tn = confusion_matrix(
            y_train,
            predictions,
            labels=[0, 1]
        ).ravel()

        sensitivity = tp / (tp + fn)
        specificity = tn / (tn + fp)

        results.append({
            "Model": name,
            "Threshold": threshold,
            "Accuracy": accuracy_score(
                y_train, predictions
            ),
            "Sensitivity": sensitivity,
            "Specificity": specificity,
            "ROC AUC": roc_auc_score(
                y_train == 0,
                malignant_probability
            ),
            "False Negatives": fn,
            "False Positives": fp
        })

results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.round(4).to_string(index=False))
