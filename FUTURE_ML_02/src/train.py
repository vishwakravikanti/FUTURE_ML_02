import joblib

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.model_selection import train_test_split

from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    classification_report,
    accuracy_score
)

def train_model(df):

    X = df["text"]

    y = df["Ticket Type"]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=5000
    )

    X_tfidf = vectorizer.fit_transform(X)

    X_train,X_test,y_train,y_test = train_test_split(
        X_tfidf,
        y,
        test_size=0.2,
        random_state=42
    )

    model = MultinomialNB()

    model.fit(X_train,y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print("Accuracy:",accuracy)

    report = classification_report(
        y_test,
        predictions
    )

    with open(
        "outputs/classification_report.txt",
        "w"
    ) as f:
        f.write(report)

    joblib.dump(
        model,
        "models/ticket_classifier.pkl"
    )

    joblib.dump(
        vectorizer,
        "models/tfidf_vectorizer.pkl"
    )

    return y_test,predictions