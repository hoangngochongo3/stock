"""Data schemas for non-technical features."""
from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, HttpUrl


class SentimentCategory(str, Enum):
    COMPANY = "company"
    SECTOR = "sector"
    MACRO = "macro"


class NewsArticle(BaseModel):
    """Schema for news articles."""

    ticker: Optional[str] = None
    title: str
    content: Optional[str] = None
    source: str
    url: HttpUrl
    published_at: datetime
    sentiment_score: Optional[float] = Field(None, ge=-1.0, le=1.0)
    sentiment_magnitude: Optional[float] = Field(None, ge=0.0, le=1.0)
    category: SentimentCategory = SentimentCategory.COMPANY


class MacroIndicator(BaseModel):
    """Schema for macroeconomic indicators."""

    indicator_name: str
    value: float
    date: datetime
    source: str


class CompanyFundamental(BaseModel):
    """Schema for company fundamental ratios."""

    ticker: str
    ratio_name: str
    value: float
    period: str  # e.g., "2023-Q4" or "2023-FY"
    report_date: datetime


class CorporateEvent(BaseModel):
    """Schema for corporate events."""

    ticker: str
    event_type: str  # e.g., "split", "dividend", "merger"
    description: str
    event_date: datetime
    impact_score: Optional[float] = Field(None, ge=-1.0, le=1.0)
