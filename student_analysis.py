import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv("studentperformance.csv")

# Display first 5 rows
print("STUDENT DATASET")
print(df.head())

# Dataset information
print("\nDATASET INFORMATION")
print(df.info())

# Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Statistical analysis
print("\nSTATISTICAL SUMMARY")
print(df.describe())

# Dataset shape
print("\nDATASET SHAPE")
print(df.shape)

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Encode Department
le = LabelEncoder()
df["Department"] = le.fit_transform(df["Department"])

print("\nENCODED DATASET")
print(df.head())

# Select input features (X)
X = df[["StudyHours", "Attendance",
        "AssignmentScore", "Department"]]

# Select target (y)
y = df["Marks"]

print("\nINPUT FEATURES (X)")
print(X.head())

print("\nTARGET (y)")
print(y.head())

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTRAIN TEST SPLIT")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)