import joblib

def get_priority(text):

    text = text.lower()

    urgent_words = [
        "urgent",
        "down",
        "failed",
        "crash",
        "error",
        "refund"
    ]

    medium_words = [
        "issue",
        "problem",
        "delay"
    ]

    for word in urgent_words:
        if word in text:
            return "High"

    for word in medium_words:
        if word in text:
            return "Medium"

    return "Low"

def predict_ticket(ticket_text):

    model = joblib.load(
        "models/ticket_classifier.pkl"
    )

    vectorizer = joblib.load(
        "models/tfidf_vectorizer.pkl"
    )

    transformed = vectorizer.transform(
        [ticket_text]
    )

    category = model.predict(
        transformed
    )[0]

    priority = get_priority(ticket_text)

    return category,priority