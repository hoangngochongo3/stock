"""Extraction modules for social media data."""
import logging
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import praw
import requests  # type: ignore

from src.config.settings import Settings
from src.data.schemas import SentimentCategory

logger = logging.getLogger(__name__)


class SocialMention:
    """Container for social media mentions."""

    def __init__(
        self,
        ticker: str,
        text: str,
        source: str,
        url: str,
        created_at: datetime,
        score: Optional[int] = None,
    ):
        self.ticker = ticker
        self.text = text
        self.source = source
        self.url = url
        self.created_at = created_at
        self.score = score  # Upvotes/etc.


class SocialExtractor(ABC):
    """Base class for social media extractors."""

    @abstractmethod
    def fetch_mentions(self, ticker: str, days_back: int = 1) -> List[SocialMention]:
        """Fetch mentions for a ticker."""
        pass


class RedditExtractor(SocialExtractor):
    """Extractor for Reddit using PRAW."""

    def __init__(self, config: Dict[str, Any]):
        """Initialize Reddit extractor with configuration."""
        self.reddit = None
        if config.get("client_id") and config.get("client_secret"):
            try:
                self.reddit = praw.Reddit(
                    client_id=config["client_id"],
                    client_secret=config["client_secret"],
                    user_agent=config["user_agent"],
                )
                self.subreddits = config["subreddits"]
            except Exception as e:
                logger.error(f"Failed to initialize PRAW: {e}")

    def fetch_mentions(self, ticker: str, days_back: int = 1) -> List[SocialMention]:
        """Fetch mentions for a ticker from Reddit."""
        if not self.reddit:
            logger.warning("Reddit extractor not initialized. Skipping.")
            return []

        mentions = []
        # Search for ticker in specified subreddits
        search_query = ticker

        try:
            # Basic version: search across subreddits
            for sub_name in self.subreddits:
                subreddit = self.reddit.subreddit(sub_name)
                # Search last N days
                # Reddit search doesn't have direct date filter, so we filter after fetching
                cutoff = datetime.now() - timedelta(days=days_back)

                for submission in subreddit.search(search_query, time_filter="day", limit=50):
                    if datetime.fromtimestamp(submission.created_utc) < cutoff:
                        continue

                    mentions.append(
                        SocialMention(
                            ticker=ticker,
                            text=f"{submission.title} {submission.selftext}",
                            source=f"reddit/r/{sub_name}",
                            url=f"https://reddit.com{submission.permalink}",
                            created_at=datetime.fromtimestamp(submission.created_utc),
                            score=submission.score,
                        )
                    )
            return mentions
        except Exception as e:
            logger.error(f"Error fetching Reddit mentions for {ticker}: {e}")
            return []


class StockTwitsExtractor(SocialExtractor):
    """Extractor for StockTwits using public symbol stream API."""

    def __init__(self):
        """Initialize StockTwits extractor."""
        self.base_url = "https://api.stocktwits.com/api/2/streams/symbol/"

    def fetch_mentions(self, ticker: str, days_back: int = 1) -> List[SocialMention]:
        """Fetch mentions for a ticker from StockTwits."""
        # Clean ticker for StockTwits (e.g., TCB.VN -> TCB)
        clean_ticker = ticker.split(".")[0] if "." in ticker else ticker
        url = f"{self.base_url}{clean_ticker}.json"

        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            data = response.json()

            mentions = []
            cutoff = datetime.now() - timedelta(days=days_back)

            for message in data.get("messages", []):
                created_at = datetime.strptime(message["created_at"], "%Y-%m-%dT%H:%M:%SZ")
                if created_at < cutoff:
                    continue

                # Check for explicit sentiment if provided by user
                # We store the text for later analysis, but could use user_sentiment if needed

                mentions.append(
                    SocialMention(
                        ticker=ticker,
                        text=message["body"],
                        source="stocktwits",
                        url=f"https://stocktwits.com/message/{message['id']}",
                        created_at=created_at,
                        score=None,  # StockTwits messages don't have a simple score in same way
                    )
                )
            return mentions
        except Exception as e:
            logger.error(f"Error fetching StockTwits mentions for {ticker}: {e}")
            return []
