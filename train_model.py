import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

data = {
    'Study_Hours': [2,3,1,4,3,2,5,4,1,6,3,5,2,4,3],
    'Parental_Education': ['High School','Bachelor','High School','Master','Bachelor',
                           'High School','Master','Bachelor','High School','PhD',
                           'Bachelor','Master','High School','Bachelor','Master'],
    'Attendance': [60,70,50,85,80,65,90,75,55,95,68,88,62,78,80],
    'Gender': ['Male','Female','Male','Female','Male','Female','Female','Male','Male','Female',
               'Male','Female','Male','Female','Male'],
    'Scores': [55,65,40,78,72,60,88,70,45,92,66,85,58,75,74]
}

df = pd.DataFrame(data)
print(df)


df_encoded = pd.get_dummies(df, columns=['Parental_Education', 'Gender'], drop_first=True)

X = df_encoded.drop('Scores', axis=1)
y = df_encoded['Scores']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = LinearRegression()
model.fit(X_train, y_train)


with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("✅ Model retrained and saved successfully as model.pkl")
