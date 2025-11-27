import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report

# load data
print("Loading data...")
df = pd.read_csv("data/IMDB Dataset.csv")
print(f"Using {len(df)} samples")
print(df.head())

X = df["review"]
y = df["sentiment"].map({"negative": 0, "positive": 1})
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nVectorizing text...")
tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# train model
print("\n" + "="*50)
print("Training Neural Network model...")
print("="*50)

model = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64),
    activation='relu',
    solver='adam',
    learning_rate_init=0.001,
    max_iter=20,
    batch_size=32,
    early_stopping=True,
    validation_fraction=0.2,
    verbose=1,
    random_state=42
)

model.fit(X_train_tfidf, y_train)

print("\nEvaluating on test set...")
y_pred = model.predict(X_test_tfidf)

# results
print("\n" + "="*50)
print("RESULTS")
print("="*50)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=['negative', 'positive']))

# my text
print("\n" + "="*50)
print("Try on custom reviews (type 'stop' to exit)")
print("="*50)

while True:
    text = input("\nWrite your review (or 'stop'): ")
    if text.lower() == "stop":
        break
    
    vector = tfidf.transform([text])
    pred = model.predict(vector)[0]
    proba = model.predict_proba(vector)[0]
    confidence = max(proba)
    print(f"Sentiment: {'positive' if pred == 1 else 'negative'} (confidence: {confidence:.2%})")