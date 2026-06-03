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
# 17. MACHINE LEARNING MODELS (Regression + Classification)
# =============================

# Classification Logistic Regression 
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Numeric Encoding 
df['gender_num'] = df['gender'].map({'male': 0, 'female': 1}).fillna(0)
df['Result_num'] = df['Result'].map({'Pass': 1, 'Fail': 0}).fillna(0)

# Features: 
X = df[['gender_num', 'Study_Hours', 'Attendance']]
y_reg = df['Percentage']      # Regression માટે
y_cls = df['Result_num']      # Classification માટે

# Split Data
X_train, X_test, y_train_reg, y_test_reg = train_test_split(X, y_reg, test_size=0.3, random_state=42)
_, _, y_train_cls, y_test_cls = train_test_split(X, y_cls, test_size=0.3, random_state=42)

# 1. Regression Model (Percentage માટે)
reg_model = LinearRegression()
reg_model.fit(X_train, y_train_reg)
y_pred_reg = reg_model.predict(X_test)

# 2. Classification Model (Pass/Fail માટે)
cls_model = LogisticRegression()
cls_model.fit(X_train, y_train_cls)
y_pred_cls = cls_model.predict(X_test)

# =============================
# 18. MODEL EVALUATION
# =============================

print("\n===== REGRESSION EVALUATION =====")
print("MAE:", mean_absolute_error(y_test_reg, y_pred_reg))
print("R2 Score:", r2_score(y_test_reg, y_pred_reg))

print("\n===== CLASSIFICATION EVALUATION =====")
print("Accuracy Score:", accuracy_score(y_test_cls, y_pred_cls) * 100, "%")

# Confusion Matrix Visual 
plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test_cls, y_pred_cls), annot=True, cmap='Blues', fmt='d')
plt.title("Confusion Matrix (Pass/Fail Prediction)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Actual vs Predicted Plot
plt.figure()
plt.scatter(y_test_reg, y_pred_reg, alpha=0.5)
plt.plot([y_test_reg.min(), y_test_reg.max()], [y_test_reg.min(), y_test_reg.max()], 'r--')
plt.title("Actual vs Predicted Percentage")
plt.show()

# =============================
# 19. UNSEEN DATA PREDICTION (NEW STUDENTS)
# =============================

print("\n" + "="*70)
print("  PREDICTION FOR NEW STUDENTS (NOT IN CSV FILE)")
print("="*70)
print("This demonstrates TRUE prediction - for students we've never seen before!")
print("The model learned patterns from 200 students and now predicts for NEW data.")
print("="*70)

# Example: Predict for multiple NEW students
print("\n--- Example Predictions for New Students ---\n")

new_students = [
    {'name': 'Raj Kumar', 'gender': 'male', 'study_hours': 8, 'attendance': 92},
    {'name': 'Priya Patel', 'gender': 'female', 'study_hours': 5, 'attendance': 78},
    {'name': 'Amit Shah', 'gender': 'male', 'study_hours': 3, 'attendance': 55},
]

for student in new_students:
    g_val = 1 if student['gender'] == 'female' else 0
    user_data = pd.DataFrame([[g_val, student['study_hours'], student['attendance']]], 
                             columns=['gender_num', 'Study_Hours', 'Attendance'])
    
    pred_pct = reg_model.predict(user_data)[0]
    pred_pct = max(0, min(100, pred_pct))
    pred_status = cls_model.predict(user_data)[0]
    
    print(f"Student: {student['name']}")
    print(f"  Input: {student['gender'].title()}, {student['study_hours']}hrs study, {student['attendance']}% attendance")
    print(f"  Predicted Percentage: {pred_pct:.2f}%")
    print(f"  Predicted Status: {'PASS ✅' if pred_status == 1 else 'FAIL ❌'}")
    print()

# Now let user input their own NEW student
print("="*70)
print("  NOW PREDICT FOR YOUR OWN NEW STUDENT")
print("="*70)

try:
    g_in = input("Enter Gender (male/female): ").lower()
    sh = float(input("Enter Study Hours (1-12): "))
    att = float(input("Enter Attendance % (0-100): "))

    g_val = 1 if g_in == 'female' else 0
    
    # Converting New Data into a DataFrame
    user_data = pd.DataFrame([[g_val, sh, att]], columns=['gender_num', 'Study_Hours', 'Attendance'])

    # 1. Percentage Prediction (Regression)
    pred_pct = reg_model.predict(user_data)[0]
    pred_pct = max(0, min(100, pred_pct)) # Keeping results between 0-100

    # 2. Pass/Fail Status Prediction (Classification)
    pred_status = cls_model.predict(user_data)[0]

    print(f"\n--- MACHINE LEARNING PREDICTION RESULT ---")
    print(f"For a NEW {g_in} student with {sh} study hours and {att}% attendance:")
    print(f"Predicted Percentage: {pred_pct:.2f}%")
    print(f"Final Status Prediction: {'PASS ✅' if pred_status == 1 else 'FAIL ❌'}")
    print("="*70)

except Exception as e:
    print("Invalid Input! Error:", e)

# ==========================================================
# END OF PROJECT
# ==========================================================
