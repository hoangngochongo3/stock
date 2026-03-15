"""News extraction modules for various sources."""
import logging
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import List, Optional

import pandas as pd
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config.settings import Settings
from src.data.schemas import NewsArticle, SentimentCategory

logger = logging.getLogger(__name__)


class NewsExtractor(ABC):
    """Base class for news extractors."""

    @abstractmethod
    def fetch_news(self, ticker: Optional[str] = None, days_back: int = 7) -> List[NewsArticle]:
        """Fetch news articles from the source."""
        pass


class VnStockExtractor(NewsExtractor):
    """Extractor using vnstock library for Vietnamese company news."""

    def fetch_news(self, ticker: Optional[str] = None, days_back: int = 7) -> List[NewsArticle]:
        if not ticker:
            logger.warning("VnStockExtractor requires a ticker")
            return []

        logger.info(f"Fetching vnstock news for {ticker}...")
        try:
            from vnstock import Company

            # Use VCI source as TCBS is deprecated
            df = Company(
                symbol=ticker.split(".")[0] if "." in ticker else ticker, source="VCI"
            ).news()
            if df is None or df.empty:
                return []

            articles = []
            cutoff_date = datetime.now() - timedelta(days=days_back)

            for _, row in df.iterrows():
                published_at = pd.to_datetime(row["public_date"])
                if published_at.tzinfo is None:
                    published_at = published_at.replace(tzinfo=None)

                if published_at < cutoff_date:
                    continue

                articles.append(
                    NewsArticle(
                        ticker=ticker,
                        title=row["news_title"],
                        content=row.get("news_short_content", ""),
                        source="VCI",
                        url=row["news_source_link"],
                        published_at=published_at,
                        category=SentimentCategory.COMPANY,
                    )
                )
            return articles
        except Exception as e:
            logger.error(f"Error fetching vnstock news for {ticker}: {e}")
            return []


class NewsAPIExtractor(NewsExtractor):
    """Extractor for international news using NewsAPI."""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://newsapi.org/v2/everything"

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def fetch_news(self, ticker: Optional[str] = None, days_back: int = 7) -> List[NewsArticle]:
        if self.api_key == "YOUR_NEWSAPI_KEY_HERE" or not self.api_key:
            logger.warning("NewsAPI key not configured. Skipping NewsAPI extraction.")
            return []

        query = ticker if ticker else "finance OR economy OR stock market"
        from_date = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")

        params = {
            "q": query,
            "from": from_date,
            "sortBy": "publishedAt",
            "apiKey": self.api_key,
            "language": "en",
        }

        try:
            response = requests.get(self.base_url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            articles = []
            for item in data.get("articles", []):
                articles.append(
                    NewsArticle(
                        ticker=ticker,
                        title=item["title"],
                        content=item["description"],
                        source=item["source"]["name"],
                        url=item["url"],
                        published_at=datetime.strptime(item["publishedAt"], "%Y-%m-%dT%H:%M:%SZ"),
                        category=SentimentCategory.COMPANY if ticker else SentimentCategory.MACRO,
                    )
                )
            return articles
        except Exception as e:
            logger.error(f"Error fetching NewsAPI news: {e}")
            return []
