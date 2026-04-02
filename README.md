#Problem Statement

News sentiment directly impacts financial markets, brand reputation,
and public opinion. This project helps analysts and businesses
track how any topic is being covered across global news sources
in real time — identifying positive, negative, and neutral trends instantly.

#Tech Stack

| Layer | Tools |
|---|---|
| Language | Python 3.10 |
| Data Wrangling | Pandas, NumPy |
| NLP / Sentiment | VADER, TextBlob |
| Visualization | Plotly, Matplotlib, WordCloud |
| Dashboard | Streamlit |
| Live Data | NewsAPI (REST API) |
| Environment | python-dotenv |

#Project Structure

news-sentiment-analyzer/
├── data/
│   ├── news_data.csv          # Raw fetched articles
│   ├── clean_news.csv         # Preprocessed text
│   └── sentiment_news.csv     # Sentiment scored data
├── src/
│   ├── fetch_news.py          # Live news fetching via API
│   ├── preprocess.py          # Text cleaning pipeline
│   ├── sentiment.py           # Dual-model sentiment scoring
│   └── visualize.py           # Standalone chart generation
├── app.py                     # Main Streamlit dashboard
├── requirements.txt           # Project dependencies
├── .env                       # API key (not pushed to GitHub)
└── README.md

#How to Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/news-sentiment-analyzer.git
cd news-sentiment-analyzer
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Get Free API Key
- Go to [newsapi.org](https://newsapi.org)
- Sign up for free
- Copy your API key

### 4. Create `.env` File
Create a file named `.env` in the root folder and add:
```

NEWS_API_KEY=414d46b8bfb74cda9c5a61de77b2af2f

### 5. Run the Streamlit App
```bash
python -m streamlit run app.py
```

### 6. Open in Browser
```
http://localhost:8501
```

---

## How to Use the Dashboard
```
1. Enter any topic in the Search box     → e.g. "AI", "Bitcoin", "India Economy"
2. Set Days Back                         → 1 to 30 days of news
3. Set Max Articles                      → 10 to 100 articles
4. Click "Fetch & Analyze"               → Live news gets fetched & scored
5. Use Sentiment Filter checkboxes       → Toggle Positive / Neutral / Negative
```
## Features

-  **Live News Fetching** — Search any topic, get real-time articles
-  **Dual NLP Scoring** — VADER + TextBlob averaged for accuracy
-  **4 KPI Metrics** — Total articles, positive, negative, avg score
-  **Sentiment Trend** — Track how sentiment shifts day by day
-  **Score Distribution** — Histogram showing scoring confidence
-  **Top Sources** — Most active news outlets for your topic
-  **Word Clouds** — Keywords in positive vs negative articles
-  **Article Table** — Full data with clickable article links
-  **Live Filters** — Toggle sentiment, date range, article count

##  Sample Insights

- 📌 Over 65% of AI-related news was Positive during analysis
- 📌 TechCrunch and BBC were the most active sources
- 📌 Negative sentiment spiked around market-related AI news
- 📌 Words like "launch", "growth", "breakthrough" dominated positive articles

---

##  What I Learned

- Building a complete end-to-end NLP pipeline from scratch
- Fetching and handling inconsistent real-world live API data
- Combining two NLP models for more robust sentiment scoring
- Deploying a live interactive dashboard using Streamlit
- Professional practices — `.env` files, modular code, Git workflow

## Future Improvements

- [ ] Add Twitter / Reddit API for social media sentiment
- [ ] Correlate news sentiment with stock price movements
- [ ] Add email alerts for sudden negative sentiment spikes
- [ ] Support multilingual sentiment analysis
- [ ] Add topic comparison side by side

---

##  Requirements
```
requests
pandas
textblob
vaderSentiment
plotly
wordcloud
streamlit
python-dotenv
matplotlib
```

Install all at once:
```bash
pip install -r requirements.txt
```

---

##  Author

**Riya Sharma**
📧 sharmariya40624@gmail.com
🔗 [LinkedIn](https://www.linkedin.com/in/riya-sharma-594022314/)
🐙 [GitHub](https://github.com/sharmariya40624-afk)
