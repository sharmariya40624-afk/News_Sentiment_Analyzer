import requests
import pandas as pd
from dotenv import load_dotenv
import os
from datetime import datetime, timedelta

# Load API key from .env file
load_dotenv()
API_KEY = os.getenv("414d46b8bfb74cda9c5a61de77b2af2f")

def fetch_news(query="technology", days_back=7, max_articles=100):
    """
    Fetch live news articles from NewsAPI.

    Args: 
        query      : topic to search (e.g. 'AI', 'stock market', 'bitcoin', 'chatgpt', 'machine learning')
        days_back  : how many days of news to fetch
        max_articles : max number of articles

    Returns:
        pandas DataFrame with articles
    """

    # Data range
    from_date = (datetime.today() - timedelta(days=days_back)).strftime('%Y-%m-%d')
    to_date = datetime.today().strftime('%Y-%m-%d')

    url = "https://newsapi.org/v2/everything"

    params = {
        "q"        : query,
        "from"     : from_date,
        "to"       : to_date,
        "language" : "en",
        "sortBy"   : "publishedAt",
        "pageSize" : max_articles,
        "apiKey"   : "414d46b8bfb74cda9c5a61de77b2af2f"
    }

    response = requests.get(url, params = params)

    # Error handling
    if response.status_code != 200:
        print(f"Error : {response.status_code} - {response.json().get('message')}")
        return None
    
    articles = response.json().get("articles", [])
    print(f"Fetched {len(articles)} articles for topic: '{query}'")

    # Parse into DataFrame
    df = pd.DataFrame([{
        "title"        : a.get("title"),
        "description"   : a.get("description", ""),
        "content"      : a.get("content", ""),
        "source"       : a.get("source", {}).get("name", ""),
        "published_at" : a.get("publishedAt", ""),
        "url"          : a.get("url", "")
     } for a in articles])
    
    # Convert data column
    df["published_at"] = pd.to_datetime(df["published_at"])

    return df


def save_news(df, filename="data/news_data.csv"):
    """Save fetched news to CSV"""
    df.to_csv(filename, index=False)
    print(f"Saved {len(df)} articles to {filename}")


 # Test it
if __name__ == "__main__":
    df = fetch_news(query="artificial intelligence", days_back=7)
    print(df[["title", "source", "published_at"]].head())
    save_news(df)
