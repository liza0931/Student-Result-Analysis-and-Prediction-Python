"""
Student Result Analysis and Prediction Project
Comprehensive data analysis and machine learning implementation
"""

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

print("="*70)
print("STUDENT RESULT ANALYSIS AND PREDICTION PROJECT")
print("="*70)

# ============================================================================
# 1. DATA GENERATION
# ============================================================================
print("\n[STEP 1] Generating Synthetic Dataset...")

# Generate 200 student records
n_students = 200

data = {
    'Student_ID': [f'STU{str(i).zfill(3)}' for i in range(1, n_students + 1)],
    'Gender': np.random.choice(['Male', 'Female'], n_students),
    'Study_Hours': np.random.randint(1, 10, n_students),
    'Attendance': np.random.randint(60, 100, n_students),
    'Previous_Scores': np.random.randint(40, 95, n_students),
    'Parent_Education': np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], n_students),
    'Internet_Access': np.random.choice(['Yes', 'No'], n_students),
    'Extra_Curricular': np.random.choice(['Yes', 'No'], n_students),
    'Sleep_Hours': np.random.randint(4, 10, n_students),
    'Final_Score': np.random.randint(45, 98, n_students)
}

df = pd.DataFrame(data)

# Introduce missing values (10% missing data)
missing_indices = np.random.choice(df.index, size=int(0.1 * len(df) * 3), replace=True)
missing_columns = np.random.choice(['Study_Hours', 'Attendance', 'Sleep_Hours'], size=len(missing_indices))

for idx, col in zip(missing_indices, missing_columns):
    df.loc[idx, col] = np.nan

# Save raw data with missing values
df.to_csv('missing_data.csv', index=False)
print(f"✓ Raw dataset created: missing_data.csv ({n_students} records, 10 columns)")

# ============================================================================
# 2. DATA LOADING
# ============================================================================
print("\n[STEP 2] Loading Dataset...")
df = pd.read_csv('missing_data.csv')
print(f"✓ Dataset loaded successfully")

# ============================================================================
# 3. DATA INSPECTION
# ============================================================================
print("\n[STEP 3] Data Inspection...")
print("\n--- Dataset Info ---")
print(df.info())

print("\n--- Dataset Description ---")
print(df.describe())

print("\n--- Data Types ---")
print(df.dtypes)

print("\n--- Missing Values ---")
missing_values = df.isnull().sum()
print(missing_values)
print(f"\nTotal missing values: {missing_values.sum()}")

# ============================================================================
# 4. DATA CLEANING
# ============================================================================
print("\n[STEP 4] Data Cleaning...")

# Handle missing values using fillna with median for numerical columns
df['Study_Hours'].fillna(df['Study_Hours'].median(), inplace=True)
df['Attendance'].fillna(df['Attendance'].median(), inplace=True)
df['Sleep_Hours'].fillna(df['Sleep_Hours'].median(), inplace=True)

# Remove duplicates
initial_rows = len(df)
df.drop_duplicates(inplace=True)
duplicates_removed = initial_rows - len(df)

print(f"✓ Missing values filled with median")
print(f"✓ Duplicates removed: {duplicates_removed}")
print(f"✓ Missing values after cleaning: {df.isnull().sum().sum()}")

# Save cleaned data
df.to_csv('clean_data.csv', index=False)
print(f"✓ Clean dataset saved: clean_data.csv")

# ============================================================================
# 5. OUTLIER DETECTION (IQR Method)
# ============================================================================
print("\n[STEP 5] Outlier Detection using IQR Method...")

numerical_cols = ['Study_Hours', 'Attendance', 'Previous_Scores', 'Sleep_Hours', 'Final_Score']

for col in numerical_cols:
    Q1 = df[col].quantile(0.25)
    Q2 = df[col].quantile(0.50)  # Median
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    print(f"\n{col}:")
    print(f"  Q1={Q1:.2f}, Q2={Q2:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f}")
    print(f"  Outliers detected: {len(outliers)}")

# ============================================================================
# 6. STATISTICAL ANALYSIS
# ============================================================================
print("\n[STEP 6] Statistical Analysis...")

# Skewness and Kurtosis
print("\n--- Skewness ---")
for col in numerical_cols:
    skewness = stats.skew(df[col])
    print(f"{col}: {skewness:.4f}")

print("\n--- Kurtosis ---")
for col in numerical_cols:
    kurtosis = stats.kurtosis(df[col])
    print(f"{col}: {kurtosis:.4f}")

# Normal Distribution Test (Shapiro-Wilk test)
print("\n--- Normal Distribution Test (Final_Score) ---")
statistic, p_value = stats.shapiro(df['Final_Score'])
print(f"Shapiro-Wilk Test: statistic={statistic:.4f}, p-value={p_value:.4f}")
if p_value > 0.05:
    print("✓ Final_Score follows normal distribution")
else:
    print("✗ Final_Score does not follow normal distribution")

# Correlation Coefficient
print("\n--- Correlation Matrix ---")
correlation_matrix = df[numerical_cols].corr()
print(correlation_matrix)

# ============================================================================
# 7. DATA VISUALIZATION
# ============================================================================
print("\n[STEP 7] Creating Visualizations...")

# Create figure with subplots
fig = plt.figure(figsize=(20, 15))

# 1. Histogram (histplot)
plt.subplot(3, 3, 1)
sns.histplot(df['Final_Score'], kde=True, color='skyblue')
plt.title('Distribution of Final Scores (Histogram)', fontsize=12, fontweight='bold')
plt.xlabel('Final Score')
plt.ylabel('Frequency')

# 2. Scatter Plot
plt.subplot(3, 3, 2)
plt.scatter(df['Study_Hours'], df['Final_Score'], alpha=0.6, c='coral')
plt.title('Study Hours vs Final Score (Scatter)', fontsize=12, fontweight='bold')
plt.xlabel('Study Hours')
plt.ylabel('Final Score')

# 3. Bar Chart
plt.subplot(3, 3, 3)
gender_avg = df.groupby('Gender')['Final_Score'].mean()
plt.bar(gender_avg.index, gender_avg.values, color=['lightblue', 'lightpink'])
plt.title('Average Final Score by Gender (Bar)', fontsize=12, fontweight='bold')
plt.xlabel('Gender')
plt.ylabel('Average Final Score')

# 4. Line Chart
plt.subplot(3, 3, 4)
study_avg = df.groupby('Study_Hours')['Final_Score'].mean().sort_index()
plt.plot(study_avg.index, study_avg.values, marker='o', color='green', linewidth=2)
plt.title('Average Score by Study Hours (Line)', fontsize=12, fontweight='bold')
plt.xlabel('Study Hours')
plt.ylabel('Average Final Score')
plt.grid(True, alpha=0.3)

# 5. Boxplot
plt.subplot(3, 3, 5)
sns.boxplot(data=df[numerical_cols], palette='Set2')
plt.title('Outlier Detection (Boxplot)', fontsize=12, fontweight='bold')
plt.xticks(rotation=45)
plt.ylabel('Values')

# 6. Heatmap
plt.subplot(3, 3, 6)
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f', 
            square=True, linewidths=1)
plt.title('Correlation Heatmap', fontsize=12, fontweight='bold')

# 7. Pie Chart
plt.subplot(3, 3, 7)
internet_counts = df['Internet_Access'].value_counts()
plt.pie(internet_counts.values, labels=internet_counts.index, autopct='%1.1f%%',
        colors=['lightgreen', 'lightcoral'], startangle=90)
plt.title('Internet Access Distribution (Pie)', fontsize=12, fontweight='bold')

# 8. Attendance Distribution
plt.subplot(3, 3, 8)
sns.histplot(df['Attendance'], bins=20, kde=True, color='purple')
plt.title('Attendance Distribution', fontsize=12, fontweight='bold')
plt.xlabel('Attendance (%)')
plt.ylabel('Frequency')

# 9. Extra Curricular vs Final Score
plt.subplot(3, 3, 9)
extra_avg = df.groupby('Extra_Curricular')['Final_Score'].mean()
plt.bar(extra_avg.index, extra_avg.values, color=['salmon', 'lightblue'])
plt.title('Extra Curricular Impact', fontsize=12, fontweight='bold')
plt.xlabel('Extra Curricular Activities')
plt.ylabel('Average Final Score')

plt.tight_layout()
plt.savefig('visualizations.png', dpi=300, bbox_inches='tight')
print("✓ All visualizations saved: visualizations.png")

# Pairplot (separate figure)
print("✓ Creating pairplot...")
pairplot_fig = sns.pairplot(df[['Study_Hours', 'Attendance', 'Previous_Scores', 'Final_Score']], 
                             diag_kind='kde', plot_kws={'alpha': 0.6})
pairplot_fig.savefig('pairplot.png', dpi=300, bbox_inches='tight')
print("✓ Pairplot saved: pairplot.png")

# ============================================================================
# 8. MACHINE LEARNING - LINEAR REGRESSION
# ============================================================================
print("\n[STEP 8] Machine Learning - Linear Regression...")

# Prepare features and target
# Convert categorical variables to numerical
df_ml = df.copy()
df_ml['Gender'] = df_ml['Gender'].map({'Male': 1, 'Female': 0})
df_ml['Internet_Access'] = df_ml['Internet_Access'].map({'Yes': 1, 'No': 0})
df_ml['Extra_Curricular'] = df_ml['Extra_Curricular'].map({'Yes': 1, 'No': 0})
df_ml['Parent_Education'] = df_ml['Parent_Education'].map({
    'High School': 1, 'Bachelor': 2, 'Master': 3, 'PhD': 4
})

# Select features
X = df_ml[['Gender', 'Study_Hours', 'Attendance', 'Previous_Scores', 
           'Parent_Education', 'Internet_Access', 'Extra_Curricular', 'Sleep_Hours']]
y = df_ml['Final_Score']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"✓ Data split: Training={len(X_train)}, Testing={len(X_test)}")

# Train model
model = LinearRegression()
model.fit(X_train, y_train)
print("✓ Linear Regression model trained")

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n" + "="*70)
print("MODEL EVALUATION RESULTS")
print("="*70)
print(f"Mean Squared Error (MSE):  {mse:.4f}")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"R² Score:                  {r2:.4f}")
print("="*70)

# Feature importance
print("\n--- Feature Coefficients ---")
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
}).sort_values('Coefficient', ascending=False)
print(feature_importance)

# Prediction vs Actual plot
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.6, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
         'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Actual Final Score', fontsize=12)
plt.ylabel('Predicted Final Score', fontsize=12)
plt.title('Actual vs Predicted Final Scores', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('prediction_results.png', dpi=300, bbox_inches='tight')
print("\n✓ Prediction plot saved: prediction_results.png")

print("\n" + "="*70)
print("PROJECT COMPLETED SUCCESSFULLY!")
print("="*70)
print("\nGenerated Files:")
print("  1. missing_data.csv - Raw dataset with missing values")
print("  2. clean_data.csv - Cleaned dataset")
print("  3. visualizations.png - All visualization charts")
print("  4. pairplot.png - Pairplot of key variables")
print("  5. prediction_results.png - ML model predictions")
print("="*70)

plt.show()
