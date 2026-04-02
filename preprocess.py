import pandas as pd
import re
import string
from textblob import TextBlob

def load_data(filepath="data/news_data.csv"):
    """Load saved news data"""
    df = pd.read_csv(filepath)
    df["published_at"] = pd.to_datetime(df["published_at"])
    print(f"✅ Loaded {len(df)} articles")
    return df


def clean_text(text):
    """
    Clean a single text string:
    - Lowercase
    - Remove URLs
    - Remove punctuation & special characters
    - Strip extra whitespace
    """
    if not isinstance(text, str):
        return ""
    
    text = text.lower()                                      # lowercase
    text = re.sub(r"http\S+|www\S+", "", text)              # remove URLs
    text = re.sub(r"<.*?>", "", text)                        # remove HTML tags
    text = re.sub(r"[^a-z\s]", "", text)                    # remove punctuation/numbers
    text = re.sub(r"\s+", " ", text).strip()                 # remove extra spaces
    
    return text


def combine_text(row):
    """Combine title + description for richer sentiment analysis"""
    title = row["title"] if isinstance(row["title"], str) else ""
    desc  = row["description"] if isinstance(row["description"], str) else ""
    return f"{title}. {desc}"


def preprocess(df):
    """
    Full preprocessing pipeline:
    1. Combine title + description
    2. Clean combined text
    3. Drop empty rows
    4. Add date features
    """
    print("🔄 Preprocessing articles...")

    # Step 1 — Combine title + description
    df["combined_text"] = df.apply(combine_text, axis=1)

    # Step 2 — Clean text
    df["clean_text"] = df["combined_text"].apply(clean_text)

    # Step 3 — Drop empty/duplicate rows
    df = df[df["clean_text"].str.strip() != ""]
    df = df.drop_duplicates(subset=["clean_text"])

    # Step 4 — Add date features (useful for trend charts later)
    df["date"]      = df["published_at"].dt.date
    df["hour"]      = df["published_at"].dt.hour
    df["day_name"]  = df["published_at"].dt.day_name()
    df["week"]      = df["published_at"].dt.isocalendar().week

    print(f"✅ Cleaned dataset: {len(df)} articles remaining")
    return df


def save_clean(df, filepath="data/clean_news.csv"):
    """Save cleaned data"""
    df.to_csv(filepath, index=False)
    print(f"💾 Saved cleaned data to {filepath}")


# Test it
if __name__ == "__main__":
    df  = load_data()
    df  = preprocess(df)
    print(df[["title", "clean_text", "date", "day_name"]].head())
    save_clean(df)