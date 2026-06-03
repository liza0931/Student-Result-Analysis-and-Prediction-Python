# ==========================================================
# 🎓 STUDENT RESULT ANALYSIS AND PREDICTION 
# ==========================================================

# =============================
# 1. IMPORT LIBRARIES
# =============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =============================
# 2. LOAD DATASET
# =============================

df = pd.read_csv("students_with_10_percent_missing.csv")

# =============================
# 3. DATA OVERVIEW
# =============================

print("\n===== TOP 5 ROWS =====")
print(df.head())

print("\n===== DESCRIPTION =====")
print(df.describe())

print("\n===== INFO =====")
df.info()

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# =============================
# 4. DATA CLEANING
# =============================

df.dropna(how='all', inplace=True)

df.fillna(df.mean(numeric_only=True), inplace=True)

df['Result'].fillna(df['Result'].mode()[0], inplace=True)
df['gender'].fillna(df['gender'].mode()[0], inplace=True)

df['gender'] = df['gender'].str.lower()

# =============================
# 5. DATA TYPE CLASSIFICATION
# =============================

print("\nQuantitative Data:")
print(df.select_dtypes(include=['int64','float64']).columns)

print("\nQualitative Data:")
print(df.select_dtypes(include=['object']).columns)

# =============================
# 6. CORRELATION HEATMAP
# =============================

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# =============================
# 7. HISTOGRAM
# =============================

plt.figure()
plt.hist(df['Percentage'], bins=10)
plt.title("Histogram of Percentage")
plt.xlabel("Percentage")
plt.ylabel("Frequency")
plt.show()

plt.figure()
plt.hist(df['Study_Hours'], bins=10)
plt.title("Histogram of Study Hours")
plt.xlabel("Study Hours")
plt.ylabel("Frequency")
plt.show()

plt.figure()
plt.hist(df['Attendance'], bins=10)
plt.title("Histogram of Attendance")
plt.xlabel("Attendance")
plt.ylabel("Frequency")
plt.show()

# =============================
# 8. SCATTER PLOT
# =============================

plt.figure()
plt.scatter(df['Study_Hours'], df['Percentage'])
plt.xlabel("Study Hours")
plt.ylabel("Percentage")
plt.title("Study Hours vs Percentage")
plt.show()


plt.figure()
plt.scatter(df['Attendance'], df['Percentage'])
plt.xlabel("Attendance")
plt.ylabel("Percentage")
plt.title("Attendance vs Percentage")
plt.show()



# =============================
# 9. PIE CHART
# =============================

plt.figure()
df['Result'].value_counts().plot.pie(autopct='%1.1f%%')
plt.title("Pass vs Fail Distribution")
plt.ylabel("")
plt.show()

# =============================
# 10. BAR CHART
# =============================

plt.figure()
sns.barplot(x='gender', y='Percentage', data=df)
plt.title("Average Percentage by Gender")
plt.show()

# =============================
# 11. LINE GRAPH
# =============================

plt.figure()
plt.plot(df['Study_Hours'], df['Percentage'], marker='o')
plt.title("Line Graph: Study Hours vs Percentage")
plt.xlabel("Study Hours")
plt.ylabel("Percentage")
plt.show()

# =============================
# 12. PAIRPLOT
# =============================

sns.pairplot(df[['Study_Hours','Attendance','English','Maths','Science','Percentage']])
plt.show()

# =============================
# 13. GENDER WISE PASS/FAIL
# =============================

print("\n===== Gender Wise Pass/Fail =====")
print(df.groupby(['gender','Result']).size().unstack())

plt.figure()
sns.countplot(x='gender', hue='Result', data=df)
plt.title("Gender Wise Pass/Fail Distribution")
plt.show()

# =============================
# 14. OUTLIER DETECTION
# =============================

Q1 = df['Percentage'].quantile(0.25)
Q3 = df['Percentage'].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df[(df['Percentage'] < lower) | (df['Percentage'] > upper)]

print("\nQ1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Total Outliers:", len(outliers))

plt.figure()
sns.boxplot(x=df['Percentage'])
plt.title("Boxplot - Outlier Detection")
plt.show()

# =============================
# 15. NORMAL DISTRIBUTION
# =============================

plt.figure()
sns.histplot(df['Percentage'], kde=True)
plt.title("Normal Distribution Curve")
plt.show()

# =============================
# 16. SKEWNESS & KURTOSIS
# =============================

print("\n===== SCIPY STATISTICS =====")

skewness = stats.skew(df['Percentage'])
kurt = stats.kurtosis(df['Percentage'])

print("Skewness:", skewness)
print("Kurtosis:", kurt)

stat, p_value = stats.normaltest(df['Percentage'])

print("Normality Test p-value:", p_value)

if p_value > 0.05:
    print("Data looks Normally Distributed")
else:
    print("Data is NOT Normally Distributed")

# =============================
# 17. LINEAR REGRESSION MODEL
# =============================

X = df[['Study_Hours','Attendance','English','Maths','Science','Hindi','Gujarati']]
y = df['Percentage']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# =============================
# 18. MODEL EVALUATION
# =============================

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n===== MODEL EVALUATION =====")

print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

# ==========================================================
# 1. GENDER ENCODING 
# ==========================================================

df['gender_num'] = df['gender'].map({'male': 0, 'female': 1})

df['gender_num'] = df['gender_num'].fillna(0)

# ==========================================================
# 2. LINEAR REGRESSION MODEL (Analysis based Prediction)
# ==========================================================
# Features: Gender, Study_Hours, Attendance
X = df[['gender_num', 'Study_Hours', 'Attendance']] 
y = df['Percentage']

# Data Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

# Testing the model
y_pred = model.predict(X_test)

# ==========================================================
# 3. MODEL EVALUATION (Accuracy Metrics)
# ==========================================================
print("\n===== MODEL EVALUATION (ML METRICS) =====")
print("Mean Absolute Error (MAE):", round(mean_absolute_error(y_test, y_pred), 2))
print("Mean Squared Error (MSE):", round(mean_squared_error(y_test, y_pred), 2))
print("R2 Score (Accuracy Index):", round(r2_score(y_test, y_pred), 4))

# ==========================================================
# 4. USER INPUT PREDICTION (The "Analysis" Part)
# ==========================================================
print("\n===== Predict Student Result Based on Analysis =====")

try:
    # User Input
    gen_in = input("Enter Gender (male/female): ").lower()
    sh_in = float(input("Enter Daily Study Hours (1-10): "))
    att_in = float(input("Enter Student Attendance % (40-100): "))

    # Gender  Numeric (User input handling)
    g_val = 1 if gen_in == 'female' else 0

    # Input  DataFrame (Columns names must match X)
    user_data = pd.DataFrame({
        'gender_num': [g_val],
        'Study_Hours': [sh_in],
        'Attendance': [att_in]
    })


    prediction = model.predict(user_data)[0]

   
    prediction = max(0, min(100, prediction))

    print(f"\n--- PREDICTION ANALYSIS ---")
    print(f"For a {gen_in} student with {sh_in} study hours and {att_in}% attendance:")
    print(f"The predicted Percentage is: {round(prediction, 2)}%")
    
    # Pass/Fail status based on prediction
    if prediction >= 33:
        print("Status: LIKELY TO PASS ✅")
    else:
        print("Status: AT RISK OF FAIL ❌")

except Exception as e:
    print("Invalid Input! Please enter numeric values for hours and attendance.")
