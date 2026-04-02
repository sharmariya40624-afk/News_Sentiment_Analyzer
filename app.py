import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
import requests
from dotenv import load_dotenv
import os
import re
from datetime import datetime, timedelta

# ── Page Config ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="News Sentiment Analyzer",
    page_icon="📰",
    layout="wide"
)

load_dotenv()
API_KEY = os.getenv("NEWS_API_KEY")
vader   = SentimentIntensityAnalyzer()


# ── Helper Functions ──────────────────────────────────────────────────
def fetch_news(query, days_back, max_articles):
    from_date = (datetime.today() - timedelta(days=days_back)).strftime('%Y-%m-%d')
    to_date   = datetime.today().strftime('%Y-%m-%d')
    url       = "https://newsapi.org/v2/everything"
    params    = {
        "q"        : query,
        "from"     : from_date,
        "to"       : to_date,
        "language" : "en",
        "sortBy"   : "publishedAt",
        "pageSize" : max_articles,
        "apiKey"   : API_KEY
    }
    response = requests.get(url, params=params)
    if response.status_code != 200:
        st.error(f"API Error: {response.json().get('message')}")
        return None

    articles = response.json().get("articles", [])
    df = pd.DataFrame([{
        "title"       : a.get("title", ""),
        "description" : a.get("description", ""),
        "source"      : a.get("source", {}).get("name", ""),
        "published_at": a.get("publishedAt", ""),
        "url"         : a.get("url", "")
    } for a in articles])

    df["published_at"] = pd.to_datetime(df["published_at"])
    return df


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def analyze(df):
    df["combined_text"] = df["title"].fillna("") + ". " + df["description"].fillna("")
    df["clean_text"]    = df["combined_text"].apply(clean_text)
    df = df[df["clean_text"].str.strip() != ""].drop_duplicates(subset=["clean_text"])

    df["vader_score"]    = df["clean_text"].apply(lambda x: vader.polarity_scores(x)["compound"])
    df["textblob_score"] = df["clean_text"].apply(lambda x: TextBlob(x).sentiment.polarity)
    df["final_score"]    = (df["vader_score"] + df["textblob_score"]) / 2
    df["sentiment"]      = df["final_score"].apply(
        lambda s: "Positive" if s >= 0.05 else ("Negative" if s <= -0.05 else "Neutral")
    )
    df["date"] = df["published_at"].dt.date
    df["hour"] = df["published_at"].dt.hour
    return df


COLOR_MAP = {
    "Positive": "#2ecc71",
    "Neutral" : "#3498db",
    "Negative": "#e74c3c"
}


# ── Sidebar ───────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/emoji/96/newspaper-emoji.png", width=80)
    st.title("⚙️ Settings")
    st.markdown("---")

    query       = st.text_input("🔍 Search Topic", value="artificial intelligence")
    days_back   = st.slider("📅 Days Back", 1, 30, 7)
    max_articles= st.slider("📰 Max Articles", 10, 100, 50)
    fetch_btn   = st.button("🚀 Fetch & Analyze", use_container_width=True)

    st.markdown("---")
    st.markdown("**Filter by Sentiment**")
    show_pos = st.checkbox("✅ Positive", value=True)
    show_neu = st.checkbox("🔵 Neutral",  value=True)
    show_neg = st.checkbox("❌ Negative", value=True)


# ── Main App ──────────────────────────────────────────────────────────
st.title("📰 Real-Time News Sentiment Analyzer")
st.markdown("Fetch live news → clean text → score sentiment → visualize insights")
st.markdown("---")

if fetch_btn:
    with st.spinner(f"Fetching news for **{query}**..."):
        raw_df = fetch_news(query, days_back, max_articles)

    if raw_df is not None:
        with st.spinner("Analyzing sentiment..."):
            df = analyze(raw_df)
        st.session_state["df"]    = df
        st.session_state["query"] = query
        st.success(f"✅ Analyzed {len(df)} articles!")

# ── Dashboard ─────────────────────────────────────────────────────────
if "df" in st.session_state:
    df    = st.session_state["df"].copy()
    query = st.session_state["query"]

    # Apply sentiment filter
    selected = []
    if show_pos: selected.append("Positive")
    if show_neu: selected.append("Neutral")
    if show_neg: selected.append("Negative")
    df = df[df["sentiment"].isin(selected)]

    # ── KPI Metrics ───────────────────────────────────────────────────
    st.subheader(f"📊 Results for: *{query}*")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📰 Total Articles", len(df))
    col2.metric("✅ Positive",        len(df[df["sentiment"] == "Positive"]))
    col3.metric("❌ Negative",        len(df[df["sentiment"] == "Negative"]))
    col4.metric("⚡ Avg Score",       f"{df['final_score'].mean():.3f}")
    st.markdown("---")

    # ── Row 1: Pie + Trend ────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🥧 Sentiment Distribution")
        counts = df["sentiment"].value_counts().reset_index()
        counts.columns = ["Sentiment", "Count"]
        fig = px.pie(
            counts, names="Sentiment", values="Count",
            color="Sentiment", color_discrete_map=COLOR_MAP, hole=0.4
        )
        fig.update_traces(textinfo="percent+label", pull=[0.05, 0, 0.05])
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("📈 Sentiment Trend Over Time")
        if df["date"].nunique() >= 2:
            daily = df.groupby(["date", "sentiment"]).size().reset_index(name="count")
            fig = px.line(
                daily, x="date", y="count", color="sentiment",
                markers=True, color_discrete_map=COLOR_MAP
            )
            fig.update_layout(hovermode="x unified")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("⚠️ Not enough date range for trend — try more days.")

    # ── Row 2: Score Histogram + Top Sources ──────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🎯 Score Distribution")
        fig = px.histogram(
            df, x="final_score", nbins=30,
            color="sentiment", color_discrete_map=COLOR_MAP,
            barmode="overlay", opacity=0.75
        )
        fig.add_vline(x=0.05,  line_dash="dash", line_color="green")
        fig.add_vline(x=-0.05, line_dash="dash", line_color="red")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("🏆 Top News Sources")
        source_counts = df["source"].value_counts().head(10).reset_index()
        source_counts.columns = ["Source", "Articles"]
        fig = px.bar(
            source_counts, x="Articles", y="Source",
            orientation="h", color="Articles",
            color_continuous_scale="Blues"
        )
        fig.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)

    # ── Row 3: Word Clouds ────────────────────────────────────────────
    st.subheader("☁️ Word Clouds")
    wc_col1, wc_col2 = st.columns(2)
    stopwords = {"the","and","for","that","this","with","from","are",
                 "was","has","will","its","have","been","said","says"}

    def make_wordcloud(text, colormap):
        wc = WordCloud(
            width=800, height=400,
            background_color="white",
            colormap=colormap,
            stopwords=stopwords,
            max_words=80
        ).generate(text)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        return fig

    with wc_col1:
        pos_text = " ".join(df[df["sentiment"] == "Positive"]["clean_text"].dropna())
        if pos_text.strip():
            st.markdown("**✅ Positive Articles**")
            st.pyplot(make_wordcloud(pos_text, "Greens"))
        else:
            st.info("No positive articles found.")

    with wc_col2:
        neg_text = " ".join(df[df["sentiment"] == "Negative"]["clean_text"].dropna())
        if neg_text.strip():
            st.markdown("**❌ Negative Articles**")
            st.pyplot(make_wordcloud(neg_text, "Reds"))
        else:
            st.info("No negative articles found.")

    # ── Row 4: Raw Data Table ─────────────────────────────────────────
    st.markdown("---")
    st.subheader("📋 Article Details")
    st.dataframe(
        df[["title", "source", "sentiment", "final_score", "published_at", "url"]]
        .sort_values("final_score", ascending=False)
        .reset_index(drop=True),
        use_container_width=True,
        height=400
    )

else:
    # ── Empty State ───────────────────────────────────────────────────
    st.info("👈 Enter a topic in the sidebar and click **Fetch & Analyze** to begin!")
    col1, col2, col3 = st.columns(3)
    col1.markdown("### 🔍\nSearch any news topic live")
    col2.markdown("### 🤖\nAI-powered sentiment scoring")
    col3.markdown("### 📊\nInteractive charts & word clouds")