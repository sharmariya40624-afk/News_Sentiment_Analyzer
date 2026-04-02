import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from collections import Counter
import re


# ── Load Data ─────────────────────────────────────────────────────────
def load_data(filepath="data/sentiment_news.csv"):
    df = pd.read_csv(filepath)
    df["published_at"] = pd.to_datetime(df["published_at"])
    df["date"] = pd.to_datetime(df["date"])
    return df


# ── 1. Sentiment Distribution Pie Chart ───────────────────────────────
def plot_sentiment_distribution(df):
    counts = df["sentiment"].value_counts().reset_index()
    counts.columns = ["Sentiment", "Count"]

    color_map = {
        "Positive": "#2ecc71",
        "Neutral" : "#3498db",
        "Negative": "#e74c3c"
    }

    fig = px.pie(
        counts,
        names="Sentiment",
        values="Count",
        title="📰 Overall Sentiment Distribution",
        color="Sentiment",
        color_discrete_map=color_map,
        hole=0.4           # donut style
    )
    fig.update_traces(textinfo="percent+label", pull=[0.05, 0, 0.05])
    fig.show()


# ── 2. Sentiment Trend Over Time ──────────────────────────────────────
def plot_sentiment_trend(df):
    daily = df.groupby(["date", "sentiment"]).size().reset_index(name="count")

    color_map = {
        "Positive": "#2ecc71",
        "Neutral" : "#3498db",
        "Negative": "#e74c3c"
    }

    fig = px.line(
        daily,
        x="date",
        y="count",
        color="sentiment",
        title="📈 Sentiment Trend Over Time",
        markers=True,
        color_discrete_map=color_map
    )
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Number of Articles",
        legend_title="Sentiment",
        hovermode="x unified"
    )
    fig.show()


# ── 3. Sentiment Score Distribution Histogram ─────────────────────────
def plot_score_distribution(df):
    fig = px.histogram(
        df,
        x="final_score",
        nbins=30,
        color="sentiment",
        title="🎯 Sentiment Score Distribution",
        color_discrete_map={
            "Positive": "#2ecc71",
            "Neutral" : "#3498db",
            "Negative": "#e74c3c"
        },
        barmode="overlay",
        opacity=0.75
    )
    fig.add_vline(x=0.05,  line_dash="dash", line_color="green", annotation_text="Positive threshold")
    fig.add_vline(x=-0.05, line_dash="dash", line_color="red",   annotation_text="Negative threshold")
    fig.update_layout(xaxis_title="Sentiment Score", yaxis_title="Article Count")
    fig.show()


# ── 4. Top News Sources Bar Chart ─────────────────────────────────────
def plot_top_sources(df, top_n=10):
    source_counts = df["source"].value_counts().head(top_n).reset_index()
    source_counts.columns = ["Source", "Articles"]

    fig = px.bar(
        source_counts,
        x="Articles",
        y="Source",
        orientation="h",
        title=f"🏆 Top {top_n} News Sources",
        color="Articles",
        color_continuous_scale="Blues"
    )
    fig.update_layout(yaxis=dict(autorange="reversed"))
    fig.show()


# ── 5. Sentiment by Source ────────────────────────────────────────────
def plot_sentiment_by_source(df, top_n=8):
    top_sources = df["source"].value_counts().head(top_n).index
    filtered    = df[df["source"].isin(top_sources)]

    avg_score = filtered.groupby("source")["final_score"].mean().reset_index()
    avg_score.columns = ["Source", "Avg Sentiment Score"]
    avg_score = avg_score.sort_values("Avg Sentiment Score", ascending=True)

    fig = px.bar(
        avg_score,
        x="Avg Sentiment Score",
        y="Source",
        orientation="h",
        title="📊 Avg Sentiment Score by News Source",
        color="Avg Sentiment Score",
        color_continuous_scale="RdYlGn"   # red = negative, green = positive
    )
    fig.add_vline(x=0, line_dash="dash", line_color="gray")
    fig.show()


# ── 6. Word Cloud ─────────────────────────────────────────────────────
def plot_wordcloud(df, sentiment=None):
    """
    Generate word cloud for all articles or a specific sentiment.
    sentiment: 'Positive', 'Negative', 'Neutral', or None (all)
    """
    if sentiment:
        text = " ".join(df[df["sentiment"] == sentiment]["clean_text"].dropna())
        title = f"{sentiment} Articles — Word Cloud"
    else:
        text  = " ".join(df["clean_text"].dropna())
        title = "All Articles — Word Cloud"

    # Remove common stopwords manually
    stopwords = set([
        "the", "and", "for", "that", "this", "with",
        "from", "are", "was", "has", "will", "its",
        "have", "been", "said", "says", "but", "not"
    ])

    wordcloud = WordCloud(
        width=900,
        height=450,
        background_color="white",
        colormap="RdYlGn",
        stopwords=stopwords,
        max_words=100
    ).generate(text)

    plt.figure(figsize=(14, 6))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.title(title, fontsize=18, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ── 7. Hourly Publishing Pattern ──────────────────────────────────────
def plot_hourly_pattern(df):
    hourly = df.groupby("hour").size().reset_index(name="count")

    fig = px.bar(
        hourly,
        x="hour",
        y="count",
        title="🕐 Articles Published by Hour of Day",
        color="count",
        color_continuous_scale="Blues"
    )
    fig.update_layout(xaxis_title="Hour (UTC)", yaxis_title="Number of Articles")
    fig.show()


# ── Run All Visualizations ────────────────────────────────────────────
if __name__ == "__main__":
    df = load_data()

    print("📊 Generating all visualizations...\n")

    plot_sentiment_distribution(df)
    plot_sentiment_trend(df)
    plot_score_distribution(df)
    plot_top_sources(df)
    plot_sentiment_by_source(df)
    plot_wordcloud(df)                        # all articles
    plot_wordcloud(df, sentiment="Positive")  # positive only
    plot_wordcloud(df, sentiment="Negative")  # negative only
    plot_hourly_pattern(df)

    print("✅ All visualizations generated!")