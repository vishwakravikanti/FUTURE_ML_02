import pandas as pd
import re

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    return text

def load_data(filepath):

    df = pd.read_csv(filepath)

    df = df.dropna()

    # Combine ticket subject and description

    df["text"] = (
        df["Ticket Subject"].astype(str)
        + " "
        + df["Ticket Description"].astype(str)
    )

    df["text"] = df["text"].apply(clean_text)

    return df