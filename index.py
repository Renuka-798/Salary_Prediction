import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import joblib
import matplotlib.pyplot as plt

# --------------------------
# 1. Load dataset
# --------------------------
df = pd.read_csv("expected_ctc.csv")

# --------------------------
# 2. Drop unnecessary ID columns
# --------------------------
drop_cols = ["IDX", "Applicant_ID"]
df = df.drop(columns=[col for col in drop_cols if col in df.columns])

# --------------------------
# 3. Separate numeric & categorical columns
# --------------------------
numeric_cols = ["Total_Experience", "Total_Experience_in_field_applied",
                "Passing_Year_Of_Graduation", "Passing_Year_Of_PG", "Passing_Year_Of_PHD",
                "No_Of_Companies_worked", "Number_of_Publications",
                "Certifications", "International_degree_any"]

categorical_cols = ["Department", "Role", "Industry", "Organization", "Designation",
                    "Education", "Graduation_Specialization", "University_Grad",
                    "PG_Specialization", "University_PG", "PHD_Specialization", "University_PHD",
                    "Curent_Location", "Preferred_location", "Inhand_Offer", "Last_Appraisal_Rating"]

target_col = "Current_CTC"  # Salary to predict

# --------------------------
# 4. Handle missing values
# --------------------------
# Numeric → fill with median
for col in numeric_cols:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].median())

# Categorical → fill with "Unknown"
for col in categorical_cols:
    if col in df.columns:
        df[col] = df[col].fillna("Unknown")

# --------------------------
# 5. Encode categorical variables
# --------------------------
le = LabelEncoder()
for col in categorical_cols:
    if col in df.columns:
        df[col] = le.fit_transform(df[col].astype(str))

# --------------------------
# 6. Scale numeric features
# --------------------------
scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

# --------------------------
# ✅ Final cleaned dataset
# --------------------------
X = df.drop(columns=[target_col, "Expected_CTC"], errors="ignore")  # Features
y = df[target_col]  # Target

X_train,X_test,Y_train,Y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train,Y_train)
y_pred = model.predict(X_test)
mae = mean_absolute_error(Y_test, y_pred)
mse = mean_squared_error(Y_test, y_pred)
r2 = r2_score(Y_test, y_pred)
print(f"Mean Absolute Error: {mae:.2f}")
print(f"Mean Squared Error: {mse:.2f}")
print(f"R-squared Value: {r2:.2f}")

plt.scatter(Y_test, y_pred)
plt.xlabel("Actual Salary")
plt.ylabel("Predicted Salary")
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')  # Line y=x for reference
plt.title("Actual vs Predicted Salary")
plt.show()  
joblib.dump(model,"Salary_prediction.joblib")
load_model=joblib.load("Salary_prediction.joblib")
def predict_salary(candidate_dict):
    # 1. Convert dict → DataFrame
    df_new = pd.DataFrame([candidate_dict])

    # 2. Handle missing values
    for col in numeric_cols:
        if col not in df_new.columns:
            df_new[col] = 0
        df_new[col] = df_new[col].fillna(df[numeric_cols].median()[col])

    for col in categorical_cols:
        if col not in df_new.columns:
            df_new[col] = "Unknown"
        df_new[col] = df_new[col].fillna("Unknown")

    # 3. Encode categorical variables using the same encoder
    for col in categorical_cols:
        if col in df_new.columns:
            # unseen categories → assign -1
            df_new[col] = df_new[col].map(lambda x: le.classes_.tolist().index(x) 
                                          if x in le.classes_ else -1)

    # 4. Scale numeric features
    df_new[numeric_cols] = scaler.transform(df_new[numeric_cols])

    # 5. Ensure all expected columns exist
    for col in X.columns:
        if col not in df_new.columns:
            df_new[col] = 0

    # 6. Reorder to match training feature order
    df_new = df_new[X.columns]

    # 7. Predict salary
    prediction = load_model.predict(df_new)[0]
    return prediction

example_input = {
    # Numerical Features
    "Total_Experience": 6,                   # 6 years overall experience
    "Total_Experience_in_field_applied": 4,  # 4 years in the same field
    "Passing_Year_Of_Graduation": 2015,
    "Passing_Year_Of_PG": 2017,
    "Passing_Year_Of_PHD": 0,                # 0 means no PhD
    "No_Of_Companies_worked": 2,
    "Number_of_Publications": 1,
    "Certifications": 3,
    "International_degree_any": 0,           # 0 = No, 1 = Yes

    # Categorical Features
    "Department": "IT",
    "Role": "Software Engineer",
    "Industry": "Information Technology",
    "Organization": "TCS",
    "Designation": "Senior Developer",
    "Education": "Post-Graduation",
    "Graduation_Specialization": "Computer Science",
    "University_Grad": "Anna University",
    "PG_Specialization": "Data Science",
    "University_PG": "VIT",
    "PHD_Specialization": "None",
    "University_PHD": "None",
    "Curent_Location": "Bangalore",
    "Preferred_location": "Hyderabad",
    "Inhand_Offer": "No",
    "Last_Appraisal_Rating": "A"
}
pred_salary=predict_salary(example_input)
print("Predicted Salary Offer:",round(pred_salary,2))
print("Shape of features (X):", X.shape)
print("Shape of target (y):", y.shape)
print("\nCleaned dataset sample:\n", X.head(10))
