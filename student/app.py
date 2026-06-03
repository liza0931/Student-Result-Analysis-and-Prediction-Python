import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ------------------ LOGIN FUNCTION ------------------
def login():
    users = pd.read_csv("users.csv", encoding="latin1")
    email = input("Enter email: ")
    password = input("Enter password: ")

    user = users[(users['email'] == email) & (users['password'] == password)]

    if not user.empty:
        role = user.iloc[0]['role']
        print(f"Login Successful as {role}")
        return role, email
    else:
        print("Invalid email or password")
        return None, None


# ------------------ DASHBOARD ------------------
def admin_dashboard():
    print("\n--- Admin Dashboard ---")
    print("1. Manage Students")
    print("2. Add Student Result")
    print("3. View Results")
    print("4. Data Analysis (EDA + Graphs)")
    print("5. Machine Learning Prediction")
    print("6. Logout")
    return input("Enter choice: ")


# ------------------ STUDENT DASHBOARD ------------------
def student_dashboard(email):
    students = pd.read_csv("students.csv", encoding="latin1")
    results = pd.read_csv("student_result.csv", encoding="latin1")

    student = students[students['email'] == email]

    if student.empty:
        print("Student details not found!")
        return

    roll_no = student.iloc[0]['roll_no']
    name = student.iloc[0]['student_name']

    print(f"\n--- Welcome {name} ---")

    student_result = results[results['roll_no'] == roll_no]

    if student_result.empty:
        print("Result not available yet.")
    else:
        print(student_result)


# ------------------ MANAGE STUDENTS ------------------
def manage_students():
    students = pd.read_csv("students.csv", encoding="latin1")

    while True:
        print("\n--- Manage Students ---")
        print("1. Add Student")
        print("2. Update Student")
        print("3. Delete Student")
        print("4. View Students")
        print("5. Back")

        choice = input("Enter choice: ")

        if choice == '1':
            students.loc[len(students)] = [
                int(input("Roll No: ")),
                input("Student Name: "),
                input("Email: "),
                input("Course: "),
                input("Semester: "),
                input("Gender: "),
                input("DOB: "),
                input("Contact: "),
                input("Parent Contact: "),
                input("City: "),
                input("State: "),
                input("Pincode: "),
                input("Admission Date: "),
                input("Blood Group: "),
                input("Guardian Name: ")
            ]
            students.to_csv("students.csv", index=False)
            print("Student added successfully!")

        elif choice == '4':
            print(students.head(20))

        elif choice == '5':
            break


# ------------------ ADD STUDENT RESULT ------------------
def add_student_result():
    students = pd.read_csv("students.csv", encoding="latin1")
    results = pd.read_csv("student_result.csv", encoding="latin1")

    roll_no = int(input("Enter Roll No: "))
    student = students[students['roll_no'] == roll_no]

    if student.empty:
        print("Student not found!")
        return

    obtained_marks = int(input("Obtained Marks: "))
    total_marks = 500
    percentage = round((obtained_marks / total_marks) * 100, 2)
    result = "Pass" if percentage >= 40 else "Fail"

    results.loc[len(results)] = [
        roll_no,
        student.iloc[0]['student_name'],
        student.iloc[0]['course'],
        obtained_marks,
        total_marks,
        percentage,
        result
    ]

    results.to_csv("student_result.csv", index=False)
    print("Result added successfully!")


# ------------------ VIEW RESULTS ------------------
def view_results():
    df = pd.read_csv("student_result.csv", encoding="latin1")
    print(df)


# ------------------ DATA ANALYSIS ------------------
def data_analysis():
    df = pd.read_csv("student_result.csv", encoding="latin1")

    print("\n--- EDA ---")
    print(df.describe())

    plt.hist(df['percentage'], bins=10)
    plt.title("Histogram - Percentage")
    plt.show()

    plt.scatter(df['obtained_marks'], df['percentage'])
    plt.title("Scatter Plot")
    plt.xlabel("Marks")
    plt.ylabel("Percentage")
    plt.show()

    df['result'].value_counts().plot.pie(autopct='%1.1f%%')
    plt.title("Pass vs Fail")
    plt.show()


# ------------------ MACHINE LEARNING ------------------
def machine_learning():
    df = pd.read_csv("student_result.csv", encoding="latin1")

    df['result_num'] = df['result'].map({'Pass': 1, 'Fail': 0})

    X = df[['obtained_marks']]
    y = df['result_num']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\nModel Accuracy:", accuracy_score(y_test, y_pred))

    marks = int(input("Enter marks to predict Pass/Fail: "))
    prediction = model.predict([[marks]])

    if prediction[0] == 1:
        print("Prediction: PASS")
    else:
        print("Prediction: FAIL")


# ------------------ MAIN ------------------
def main():
    role, email = login()

    if role == "admin":
        while True:
            ch = admin_dashboard()
            if ch == '1':
                manage_students()
            elif ch == '2':
                add_student_result()
            elif ch == '3':
                view_results()
            elif ch == '4':
                data_analysis()
            elif ch == '5':
                machine_learning()
            elif ch == '6':
                break

    elif role == "student":
        student_dashboard(email)

    else:
        print("Login failed!")


if __name__ == "__main__":
    main()
