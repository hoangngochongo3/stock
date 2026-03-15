"""Module for processing and ingesting news articles."""
import logging
from hashlib import md5
from typing import List

from sqlalchemy.orm import Session

from src.data.models import NewsArticleModel
from src.data.schemas import NewsArticle, SentimentCategory

logger = logging.getLogger(__name__)


class NewsProcessor:
    """Processes news articles: deduplication and ingestion."""

    def __init__(self, db: Session):
        self.db = db

    def _get_article_hash(self, article: NewsArticle) -> str:
        """Create a hash based on URL and title to identify unique articles."""
        hash_input = f"{article.url}_{article.title}"
        return md5(hash_input.encode()).hexdigest()

    def article_exists(self, url: str) -> bool:
        """Check if an article with the same URL already exists."""
        return (
            self.db.query(NewsArticleModel).filter(NewsArticleModel.url == str(url)).first()
            is not None
        )

    def _categorize_article(self, article: NewsArticle) -> SentimentCategory:
        """Basic keyword-based categorization."""
        text = (article.title + " " + (article.content or "")).lower()

        macro_keywords = ["gdp", "inflation", "interest rate", "fed", "sbv", "economy", "macro"]
        sector_keywords = ["banking", "real estate", "technology", "energy", "retail"]

        if any(kw in text for kw in macro_keywords):
            return SentimentCategory.MACRO
        if any(kw in text for kw in sector_keywords):
            return SentimentCategory.SECTOR
        return SentimentCategory.COMPANY

    def ingest_articles(self, articles: List[NewsArticle]) -> int:
        """Ingest a list of articles into the database, skipping duplicates."""
        count = 0
        for article in articles:
            if self.article_exists(article.url):
                logger.debug(f"Article already exists: {article.url}")
                continue

            category = article.category
            if category == SentimentCategory.COMPANY and article.ticker is None:
                category = self._categorize_article(article)

            model = NewsArticleModel(
                ticker_symbol=article.ticker,
                title=article.title,
                content=article.content,
                source=article.source,
                url=str(article.url),
                published_at=article.published_at,
                sentiment_score=article.sentiment_score,
                sentiment_magnitude=article.sentiment_magnitude,
                category=category.value,
            )
            self.db.add(model)
            count += 1

        try:
            self.db.commit()
            logger.info(f"Successfully ingested {count} new articles.")
            return count
        except Exception as e:
            self.db.rollback()
            logger.error(f"Error ingesting articles: {e}")
            return 0
