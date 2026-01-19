import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score
import joblib

# Load the dataset
df = pd.read_csv('StudentsPerformance.csv')

# Encode categorical columns
le_gender = LabelEncoder()
le_parental = LabelEncoder()
le_lunch = LabelEncoder()
le_test_prep = LabelEncoder()
le_race = LabelEncoder()

df['gender'] = le_gender.fit_transform(df['gender'])
df['parental level of education'] = le_parental.fit_transform(df['parental level of education'])
df['lunch'] = le_lunch.fit_transform(df['lunch'])
df['test preparation course'] = le_test_prep.fit_transform(df['test preparation course'])
df['race/ethnicity'] = le_race.fit_transform(df['race/ethnicity'])

# Features (X) and target (y)
X = df.drop('race/ethnicity', axis=1)
y = df['race/ethnicity']

# Scale the three scores
scaler = StandardScaler()
X[['math score', 'reading score', 'writing score']] = scaler.fit_transform(X[['math score', 'reading score', 'writing score']])

# Split data and train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Quick check
y_pred = model.predict(X_test)
print("Accuracy on test data:", accuracy_score(y_test, y_pred))

# Save everything
joblib.dump(model, 'student_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(le_race, 'le_race.pkl')
joblib.dump(le_gender, 'le_gender.pkl')
joblib.dump(le_parental, 'le_parental.pkl')
joblib.dump(le_lunch, 'le_lunch.pkl')
joblib.dump(le_test_prep, 'le_test_prep.pkl')

print("Model and encoders saved successfully!")