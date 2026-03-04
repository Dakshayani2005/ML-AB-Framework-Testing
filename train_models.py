#!/usr/bin/env python3
"""
Train and serialize ML models for A/B testing.
This script creates two model variants (A and B) using different algorithms or hyperparameters.
"""
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

# Set random seed for reproducibility
np.random.seed(42)

print("Loading dataset...")
data = load_breast_cancer()
X = data.data
y = data.target

print(f"Dataset shape: {X.shape}")
print(f"Classes: {np.unique(y)}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Model A - Logistic Regression
print("\nTraining Model A (Logistic Regression)...")
model_a = LogisticRegression(max_iter=1000, random_state=42, C=0.1)
model_a.fit(X_train_scaled, y_train)
accuracy_a = model_a.score(X_test_scaled, y_test)
print(f"Model A Accuracy: {accuracy_a:.4f}")

# Train Model B - XGBoost
print("Training Model B (XGBoost)...")
model_b = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42,
    verbosity=0
)
model_b.fit(X_train_scaled, y_train)
accuracy_b = model_b.score(X_test_scaled, y_test)
print(f"Model B Accuracy: {accuracy_b:.4f}")

# Create models directory
os.makedirs("api/models", exist_ok=True)

# Save models with scaler for preprocessing
print("\nSaving models...")

# Model A: Logistic Regression with scaler
with open("api/models/model_A.pkl", "wb") as f:
    pickle.dump({"model": model_a, "scaler": scaler}, f)
print("Saved Model A to api/models/model_A.pkl")

# Model B: XGBoost with scaler
with open("api/models/model_B.pkl", "wb") as f:
    pickle.dump({"model": model_b, "scaler": scaler}, f)
print("Saved Model B to api/models/model_B.pkl")

print("\nModel training complete!")
print(f"Model A (Logistic Regression): {accuracy_a:.4f}")
print(f"Model B (XGBoost): {accuracy_b:.4f}")
