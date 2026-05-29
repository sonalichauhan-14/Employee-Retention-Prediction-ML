# install libraries
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from joblib import dump
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
import json

# load dataset
train = pd.read_csv('aug_train.csv')

# handle null values
obj_col = ['gender','enrolled_university','education_level','major_discipline','experience',
           'company_size','company_type','last_new_job']

for col in obj_col:
    train[col]=train[col].fillna('Missing')

# drop  employee id
train = train.drop('enrollee_id',axis=1)

# Label encoder
le_gender = LabelEncoder()
le_exp = LabelEncoder()
le_edu = LabelEncoder()
le_univ = LabelEncoder()

# Fit LabelEncoder
train['gender'] = le_gender.fit_transform(train['gender'])
train['relevent_experience'] = le_exp.fit_transform(train['relevent_experience'])
train['education_level'] = le_edu.fit_transform(train['education_level'])
train['enrolled_university'] = le_univ.fit_transform(train['enrolled_university'])
# Save Encoders
dump(le_gender, "le_gender.joblib")
dump(le_exp, "le_exp.joblib")
dump(le_edu, "le_edu.joblib")
dump(le_univ, "le_univ.joblib")


# Convert int to time 
train['training_hours']=pd.to_timedelta(train['training_hours'],unit='h')

# Create new columns
train['days']=train['training_hours'].dt.days
train['hours']=train['training_hours'].dt.components.hours
train['minutes']=train['training_hours'].dt.components.minutes

# drop training_hour column
train = train.drop(columns=['training_hours'])

# declare X and Y
X = pd.get_dummies(train.drop(columns=['target']), drop_first=True)
y = train['target'].values

# Save feature columns so you can recreate the same input vector in Streamlit
feature_columns = X.columns.tolist()
with open("feature_columns.json", "w") as f:
    json.dump(feature_columns, f)

# Spliting 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

# MinMax scaler
scaler = MinMaxScaler()
# fit only on training data
X_train_s = scaler.fit_transform(X_train)
# transform the test data
X_test_s = scaler.transform(X_test)
# save minmax scaler
dump(scaler,'MinMax_scaler.joblib')

# Smote 
sm = SMOTE(random_state=42)
X_train_sm, y_train_sm = sm.fit_resample(X_train_s, y_train)

# Create model
model = LogisticRegression(max_iter=1000)
# Train on SMOTE data
model.fit(X_train_sm, y_train_sm)

# predict the model
y_pred = model.predict(X_test_s)


# Save the model
dump(model, "Logistic_Regression_model.joblib")


print("Saved: employee_model.joblib, encoders (le_*.joblib), minmax_scaler.joblib, feature_columns.json")

