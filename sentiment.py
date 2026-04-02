import pandas as pd
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Initialize VADER
vader = SentimentIntensityAnalyzer()


# ── 1. TextBlob Sentiment ──────────────────────────────────────────────
def get_textblob_sentiment(text):
    """
    Returns polarity score using TextBlob
    Range: -1.0 (negative) to +1.0 (positive)
    """
    try:
        return TextBlob(text).sentiment.polarity
    except:
        return 0.0


# ── 2. VADER Sentiment ────────────────────────────────────────────────
def get_vader_sentiment(text):
    """
    Returns compound score using VADER
    Range: -1.0 (negative) to +1.0 (positive)
    VADER is better for short, news-style text
    """
    try:
        return vader.polarity_scores(text)["compound"]
    except:
        return 0.0


# ── 3. Label based on score ───────────────────────────────────────────
def label_sentiment(score):
    """
    Convert numeric score to human-readable label
    """
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"


# ── 4. Full Sentiment Pipeline ────────────────────────────────────────
def analyze_sentiment(df):
    """
    Applies both TextBlob and VADER sentiment scoring.
    Uses VADER as the primary score (better for news text).
    """
    print("🔄 Analyzing sentiment...")

    # TextBlob scores
    df["textblob_score"] = df["clean_text"].apply(get_textblob_sentiment)

    # VADER scores
    df["vader_score"] = df["clean_text"].apply(get_vader_sentiment)

    # Final score = average of both (more robust)
    df["final_score"] = (df["textblob_score"] + df["vader_score"]) / 2

    # Sentiment labels
    df["sentiment"] = df["final_score"].apply(label_sentiment)

    # Confidence: how far score is from 0 (0 = uncertain, 1 = very confident)
    df["confidence"] = df["final_score"].abs().round(2)

    print("✅ Sentiment analysis complete!")
    print(df["sentiment"].value_counts())
    return df


def save_sentiment(df, filepath="data/sentiment_news.csv"):
    """Save sentiment results"""
    df.to_csv(filepath, index=False)
    print(f"💾 Saved sentiment data to {filepath}")


def summary_stats(df):
    """Print a quick sentiment summary"""
    print("\n📊 Sentiment Summary")
    print("=" * 35)
    total = len(df)
    for label in ["Positive", "Neutral", "Negative"]:
        count = len(df[df["sentiment"] == label])
        pct   = round((count / total) * 100, 1)
        bar   = "█" * int(pct / 5)
        print(f"{label:<10} {bar:<20} {pct}%")
    print(f"\nAvg Sentiment Score : {df['final_score'].mean():.3f}")
    print(f"Most Positive Article: {df.loc[df['final_score'].idxmax(), 'title'][:60]}...")
    print(f"Most Negative Article: {df.loc[df['final_score'].idxmin(), 'title'][:60]}...")


# ── Test it ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = pd.read_csv("data/clean_news.csv")
    df = analyze_sentiment(df)
    summary_stats(df)
    save_sentiment(df)