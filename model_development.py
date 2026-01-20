import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

# 1. Load Data
df = pd.read_csv('data.csv')

# 2. Feature Selection (Selecting 5 features)
features = ['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean']
X = df[features]
y = df['diagnosis'] # Target

# 3. Preprocessing
# Encode target: Malignant -> 1, Benign -> 0
le = LabelEncoder()
y = le.fit_transform(y)

# 4. Scaling (Mandatory for Logistic Regression)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 6. Train Logistic Regression
model = LogisticRegression()
model.fit(X_train, y_train)

# 7. Evaluate
y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
print(classification_report(y_test, y_pred))

# 8. Save Model, Scaler, and Label Names
os.makedirs('model', exist_ok=True)
joblib.dump(model, 'model/breast_cancer_model.pkl')
joblib.dump(scaler, 'model/scaler.pkl')
joblib.dump(le.classes_, 'model/classes.pkl') 

print("Training Complete. Files saved in /model/ folder.")