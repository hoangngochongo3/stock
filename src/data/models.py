"""SQLAlchemy models for stock analysis data."""
from datetime import datetime

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Index, Integer, String, Text

from src.data.database import Base


class Ticker(Base):
    """Model for stock tickers."""

    __tablename__ = "tickers"

    id = Column(Integer, primary_key=True)
    symbol = Column(String(20), unique=True, nullable=False, index=True)
    name = Column(String(255))
    exchange = Column(String(50))
    sector = Column(String(100))
    industry = Column(String(100))
    created_at = Column(DateTime, default=datetime.utcnow)


class NewsArticleModel(Base):
    """Model for news articles and sentiment."""

    __tablename__ = "news_articles"

    id = Column(Integer, primary_key=True)
    ticker_symbol = Column(String(20), index=True)  # Can be null for general macro news
    title = Column(String(500), nullable=False)
    content = Column(Text)
    source = Column(String(100))
    url = Column(String(1024), unique=True, nullable=False)
    published_at = Column(DateTime, nullable=False, index=True)
    sentiment_score = Column(Float)
    sentiment_magnitude = Column(Float)
    category = Column(String(50))  # company, sector, macro
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (Index("idx_news_published_ticker", "published_at", "ticker_symbol"),)


class MacroIndicatorModel(Base):
    """Model for macroeconomic indicators."""

    __tablename__ = "macro_indicators"

    id = Column(Integer, primary_key=True)
    indicator_name = Column(String(100), nullable=False, index=True)
    value = Column(Float, nullable=False)
    date = Column(DateTime, nullable=False, index=True)
    source = Column(String(100))
    created_at = Column(DateTime, default=datetime.utcnow)


class CompanyFundamentalModel(Base):
    """Model for company fundamental ratios."""

    __tablename__ = "company_fundamentals"

    id = Column(Integer, primary_key=True)
    ticker_symbol = Column(String(20), nullable=False, index=True)
    ratio_name = Column(String(100), nullable=False)
    value = Column(Float, nullable=False)
    period = Column(String(20), nullable=False)  # e.g., "2023-Q4"
    report_date = Column(DateTime, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class SocialMentionModel(Base):
    """Model for social media mentions."""

    __tablename__ = "social_mentions"

    id = Column(Integer, primary_key=True)
    ticker_symbol = Column(String(20), nullable=False, index=True)
    text = Column(Text, nullable=False)
    source = Column(String(100))
    url = Column(String(1024), unique=True)
    sentiment_score = Column(Float)
    engagement_score = Column(Integer)  # upvotes, etc.
    published_at = Column(DateTime, nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class SentimentAggregateModel(Base):
    """Model for aggregated sentiment scores."""

    __tablename__ = "sentiment_aggregates"

    id = Column(Integer, primary_key=True)
    ticker_symbol = Column(String(20), nullable=False, index=True)
    average_score = Column(Float, nullable=False)
    mention_count = Column(Integer, default=0)
    source_type = Column(String(50))  # news, social, total
    date = Column(DateTime, nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (Index("idx_sentiment_ticker_date", "ticker_symbol", "date"),)
