"""
Student Result Prediction System
Make predictions for new students using trained model
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle

print("="*70)
print("STUDENT RESULT PREDICTION SYSTEM")
print("="*70)

# Load cleaned data
print("\n[1] Loading cleaned dataset...")
df = pd.read_csv('clean_data.csv')
print(f"✓ Dataset loaded: {len(df)} records")

# Prepare data for machine learning
print("\n[2] Preparing data for training...")
df_ml = df.copy()

# Convert categorical to numerical
df_ml['Gender'] = df_ml['Gender'].map({'Male': 1, 'Female': 0})
df_ml['Internet_Access'] = df_ml['Internet_Access'].map({'Yes': 1, 'No': 0})
df_ml['Extra_Curricular'] = df_ml['Extra_Curricular'].map({'Yes': 1, 'No': 0})
df_ml['Parent_Education'] = df_ml['Parent_Education'].map({
    'High School': 1, 'Bachelor': 2, 'Master': 3, 'PhD': 4
})

# Features and target
X = df_ml[['Gender', 'Study_Hours', 'Attendance', 'Previous_Scores', 
           'Parent_Education', 'Internet_Access', 'Extra_Curricular', 'Sleep_Hours']]
y = df_ml['Final_Score']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
print("\n[3] Training Linear Regression model...")
model = LinearRegression()
model.fit(X_train, y_train)
print("✓ Model trained successfully")

# Evaluate on test set
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
