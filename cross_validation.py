from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer, recall_score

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

scoring = {
    "accuracy": "accuracy",
    "sensitivity": make_scorer(recall_score, pos_label=0),
    "specificity": make_scorer(recall_score, pos_label=1)
}

results = cross_validate(
    model, X_train, y_train, cv=cv, scoring=scoring
)

for metric in scoring:
    scores = results[f"test_{metric}"]
    print(f"\n{metric.capitalize()}:")
    print("Fold scores:", scores.round(4))
    print(f"Mean: {scores.mean():.2%}")
    print(f"Standard deviation: {scores.std():.2%}")
