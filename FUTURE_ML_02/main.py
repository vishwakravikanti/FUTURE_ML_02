from src.preprocess import load_data

from src.train import train_model

from src.predict import predict_ticket

from src.visualize import plot_confusion_matrix

def main():

    print("Loading Dataset...")

    df = load_data(
        "data/customer_support_tickets.csv"
    )

    print("Training Model...")

    y_test,predictions = train_model(df)

    print("Creating Confusion Matrix...")

    plot_confusion_matrix(
        y_test,
        predictions
    )

    print("\nSample Prediction")

    sample_ticket = """
    My internet connection is down
    and service has failed completely.
    """

    category,priority = predict_ticket(
        sample_ticket
    )

    print(
        "Category:",
        category
    )

    print(
        "Priority:",
        priority
    )

if __name__ == "__main__":
    main()