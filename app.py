import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

# ----------------------------------
# PAGE CONFIG
# ----------------------------------
st.set_page_config(page_title="Placement Prediction System", layout="wide")

st.markdown("<h1 style='text-align:center;'>🎓 Placement Prediction System</h1>", unsafe_allow_html=True)
st.info("Enter student details to predict Placement Status and Expected Salary")

# ----------------------------------
# LOAD DATA
# ----------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("merged_placement_data.csv")

df = load_data()

# ----------------------------------
# TARGET COLUMNS
# ----------------------------------
TARGET_CLASS = "placement_status"
TARGET_REG = "salary_lpa"

# ----------------------------------
# BASIC CLEANING
# ----------------------------------
df_clean = df.copy()

for col in df_clean.columns:
    if df_clean[col].dtype == "object":
        df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
    else:
        df_clean[col].fillna(df_clean[col].median(), inplace=True)

df_clean.drop(columns=["Student_ID"], inplace=True, errors="ignore")

# ----------------------------------
# ENCODE TARGET
# ----------------------------------
target_encoder = LabelEncoder()
df_clean[TARGET_CLASS] = target_encoder.fit_transform(df_clean[TARGET_CLASS])
placed_label = target_encoder.transform(["Placed"])[0]

# ----------------------------------
# ENCODE FEATURES
# ----------------------------------
label_encoders = {}
feature_cols = df_clean.drop([TARGET_CLASS, TARGET_REG], axis=1)

for col in feature_cols.select_dtypes(include="object").columns:
    le = LabelEncoder()
    df_clean[col] = le.fit_transform(df_clean[col])
    label_encoders[col] = le

# ----------------------------------
# FEATURES & TARGETS
# ----------------------------------
X = df_clean.drop([TARGET_CLASS, TARGET_REG], axis=1)
y = df_clean[TARGET_CLASS]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ----------------------------------
# CLASSIFICATION MODEL
# ----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    class_weight="balanced",
    random_state=42
)
clf.fit(X_train, y_train)

# ----------------------------------
# REGRESSION MODEL (PLACED ONLY)
# ----------------------------------
placed_df = df_clean[df_clean[TARGET_CLASS] == placed_label]

X_reg = placed_df.drop([TARGET_CLASS, TARGET_REG], axis=1)
y_reg = placed_df[TARGET_REG]

X_reg_scaled = scaler.transform(X_reg)

Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg_scaled, y_reg, test_size=0.2, random_state=42
)

reg = RandomForestRegressor(
    n_estimators=150,
    max_depth=12,
    random_state=42
)
reg.fit(Xr_train, yr_train)

# ----------------------------------
# USER INPUT (ORDERED FOR UI)
# ----------------------------------
st.subheader("🧑‍🎓 Enter Student Details")

user_input = {}

user_input["branch"] = st.selectbox("Branch", label_encoders["branch"].classes_)
user_input["cgpa"] = st.number_input("CGPA", min_value=0.0, max_value=10.0, step=0.1)
user_input["tenth_percentage"] = st.number_input("10th Percentage", min_value=0.0, max_value=100.0, step=0.1)
user_input["twelfth_percentage"] = st.number_input("12th Percentage", min_value=0.0, max_value=100.0, step=0.1)
user_input["gender"] = st.selectbox("Gender", label_encoders["gender"].classes_)

user_input["attendance_percentage"] = st.number_input("Attendance Percentage", min_value=0.0, step=0.1)
user_input["backlogs"] = st.number_input("Backlogs", min_value=0, step=1)
user_input["projects_completed"] = st.number_input("Projects Completed", min_value=0, step=1)
user_input["internships_completed"] = st.number_input("Internships Completed", min_value=0, step=1)
user_input["hackathons_participated"] = st.number_input("Hackathons Participated", min_value=0, step=1)
user_input["certifications_count"] = st.number_input("Certifications Count", min_value=0, step=1)

user_input["extracurricular_involvement"] = st.selectbox(
    "Extracurricular Involvement",
    label_encoders["extracurricular_involvement"].classes_
)

user_input["part_time_job"] = st.selectbox(
    "Part Time Job",
    label_encoders["part_time_job"].classes_
)

user_input["coding_skill_rating"] = st.slider("Coding Skill Rating", 0, 10, 0)
user_input["communication_skill_rating"] = st.slider("Communication Skill Rating", 0, 10, 0)
user_input["aptitude_skill_rating"] = st.slider("Aptitude Skill Rating", 0, 10, 0)

user_input["stress_level"] = st.slider("Stress Level", 0, 10, 0)
user_input["study_hours_per_day"] = st.number_input("Study Hours Per Day", min_value=0.0, step=0.1)
user_input["sleep_hours"] = st.number_input("Sleep Hours", min_value=0.0, step=0.1)

user_input["family_income_level"] = st.selectbox(
    "Family Income Level",
    label_encoders["family_income_level"].classes_
)

user_input["city_tier"] = st.selectbox(
    "City Tier",
    label_encoders["city_tier"].classes_
)

user_input["internet_access"] = st.selectbox(
    "Internet Access",
    label_encoders["internet_access"].classes_
)

# ----------------------------------
# VALIDATION (UNCHANGED)
# ----------------------------------
invalid_input = (
    user_input["cgpa"] <= 5 or user_input["cgpa"] >= 10 or
    user_input["tenth_percentage"] <= 35 or user_input["tenth_percentage"] >= 100 or
    user_input["twelfth_percentage"] <= 40 or user_input["twelfth_percentage"] >= 100 or
    user_input["study_hours_per_day"] <= 0 or
    user_input["attendance_percentage"] <= 0 or
    user_input["coding_skill_rating"] == 0 or
    user_input["communication_skill_rating"] == 0 or
    user_input["aptitude_skill_rating"] == 0 or
    user_input["sleep_hours"] <= 4 or
    user_input["stress_level"] == 0
)

# ----------------------------------
# PREDICTION (FIX APPLIED HERE)
# ----------------------------------
if st.button("🔮 Predict"):
    if invalid_input:
        st.warning("⚠ Please enter valid values for all required fields.")
    else:
        input_df = pd.DataFrame([user_input])

        # 🔑 FIX: MATCH TRAINING FEATURE ORDER
        input_df = input_df.reindex(columns=X.columns)

        for col in input_df.columns:
            if col in label_encoders:
                input_df[col] = label_encoders[col].transform(input_df[col])

        input_scaled = scaler.transform(input_df)
        proba = clf.predict_proba(input_scaled)[0]
        placed_proba = proba[placed_label]

        st.write(f"Placement Probability: {placed_proba:.2f}")

        if placed_proba >= 0.65:
            salary = reg.predict(input_scaled)[0]
            st.success("✅ Placement Status: PLACED")
            st.success(f"💰 Expected Salary: {salary:.2f} LPA")
       
        elif user_input["cgpa"] < 5 or user_input["backlogs"] > 2:
            st.error("❌ Placement Status: NOT PLACED")

