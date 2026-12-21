import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
import os

import kagglehub
import pandas as pd

main_path = os.path.dirname(os.path.abspath(__file__))

csv_path = "data" + "/spam.csv"
renamed_csv_path = "data" + "/spam_renamed.csv"

# download the dataset from Kaggle if it doesn't exist
if not os.path.exists(csv_path) and not os.path.exists(renamed_csv_path):
    path = kagglehub.dataset_download("uciml/sms-spam-collection-dataset")

    print("Path to dataset files:", path)

    data = pd.read_csv(path + "/spam.csv", encoding='latin-1')

    data.to_csv(csv_path, index=False)

if not os.path.exists(renamed_csv_path):
    data = pd.read_csv(csv_path, encoding='latin-1')
    df = data[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'message'})
    df.to_csv(renamed_csv_path, index=False)
else:
    df = pd.read_csv(renamed_csv_path)

print(df.head())

# check distribution of labels
print(df['label'].value_counts())

# check for missing values
print(df.isnull().sum())

# encode labels to binary values
encoding = {'ham': 0, 'spam': 1}
df['label'] = df['label'].map(encoding)
print(df.head())

# train a simple model using TF-IDF vectorization and logistic regression
# TF-IDF vectorization converts text data into numerical features based on the frequency of words in the documents, while logistic regression is a linear model used for binary classification tasks.

X = df['message']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = make_pipeline(TfidfVectorizer(), LogisticRegression())
model.fit(X_train, y_train)

# evaluate the model
accuracy = model.score(X_test, y_test)
print(f"Model accuracy: {accuracy:.2f}")

# save the model to a file
model_path = "model/spam_model.pkl"
joblib.dump(model, model_path)
print(f"Model saved to {model_path}")
