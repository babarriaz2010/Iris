import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# 1. Load your local Kaggle file
# If it's in the same folder, just use the file name:
df = pd.read_csv('Iris.csv')

# Look at the first 5 rows to verify columns
# print("--- First 5 Rows ---")
# print(df.head())

# 2. Clean the Data
# Kaggle's Iris dataset usually has an 'Id' column. Let's drop it.
if 'Id' in df.columns:
    df = df.drop(columns=['Id'])

# 3. Separate Features (X) and Target (y)
# Features are everything except the 'Species' column
X = df.drop(columns=['Species'])
y = df['Species']

# print("\n--- Features ---")
# print(X.head())
# print("\n--- Target Classes ---")
# print(y.unique())

# Create a pairplot using the exact column names from your local CSV
# sns.pairplot(df, hue='Species', palette='Set2')
# If your column names have different casing (e.g., 'species'), match it exactly
# plt.show()


# Split into 80% train and 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# Predict and Evaluate
y_pred = model.predict(X_test_scaled)

# print(f"Model Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
# print("\nDetailed Classification Report:")
# print(classification_report(y_test, y_pred))


# 1. Load Kaggle's test data (For practice, we use Iris.csv)
test_df = pd.read_csv('Iris.csv') 

# 2. Keep the IDs safe for the submission file (if 'Id' exists)
if 'Id' in test_df.columns:
    test_ids = test_df['Id']
else:
    # If there is no ID column, create dummy IDs starting from 1
    test_ids = np.arange(1, len(test_df) + 1)

# 3. Drop 'Id' AND 'Species' columns so features match your training data exactly
columns_to_drop = []
if 'Id' in test_df.columns:
    columns_to_drop.append('Id')
if 'Species' in test_df.columns:
    columns_to_drop.append('Species')

X_test_competition = test_df.drop(columns=columns_to_drop)

# 4. Scale the competition test features using your existing scaler
X_test_competition_scaled = scaler.transform(X_test_competition)

# 5. Generate predictions using your trained model
competition_predictions = model.predict(X_test_competition_scaled)

# 6. Create the submission DataFrame matching Kaggle's requirements
submission = pd.DataFrame({
    'Id': test_ids,
    'Species': competition_predictions
})

# 7. Save to a CSV file
submission.to_csv('my_iris_submission.csv', index=False)
print("Submission file 'my_iris_submission.csv' successfully created!")




