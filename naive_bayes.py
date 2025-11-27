import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# load data
df = pd.read_csv("data/IMDB Dataset.csv")

print(df.head())

X = df["review"]
y = df["sentiment"].map({"negative": 0, "positive": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# train naive bayes
nb = MultinomialNB()
nb.fit(X_train_tfidf, y_train)

y_pred = nb.predict(X_test_tfidf)

# result
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification report:")
print(classification_report(y_test, y_pred))

# my text
while True:
    text = input("\nWrite your review (or 'stop'): ")
    if text.lower() == "stop":
        break
    vector = tfidf.transform([text])
    pred = nb.predict(vector)[0]
    print("Sentiment:", "positive" if pred == 1 else "negative")
