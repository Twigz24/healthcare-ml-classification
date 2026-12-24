from sklearn.datasets import load_breast_cancer
import pandas as pd

# Load the publicly available breast cancer dataset
dataset = load_breast_cancer()

# Convert the dataset into a Pandas DataFrame
df = pd.DataFrame(dataset.data, columns=dataset.feature_names)

# Add the classification target
df["target"] = dataset.target

# Display basic dataset information
print("Dataset dimensions:", df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nClassification labels:")
print(dataset.target_names)

print("\nClass distribution:")
print(df["target"].value_counts())

print("\nMissing values:", df.isnull().sum().sum())

print("\nStatistical summary:")
print(df.describe())
