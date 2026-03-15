"""Script to ingest and analyze social media mentions for stock sentiment."""
import argparse
import logging
from datetime import datetime, timedelta
from typing import List

from src.config.settings import Settings
from src.data.database import DatabaseManager
from src.data.models import SentimentAggregateModel, SocialMentionModel
from src.data.sentiment_analyzer import SentimentAnalyzer
from src.data.social_extractor import (
    RedditExtractor,
    SocialExtractor,
    SocialMention,
    StockTwitsExtractor,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SocialProcessor:
    """Processes social media mentions: sentiment analysis and ingestion."""

    def __init__(self, db_session, analyzer: SentimentAnalyzer):
        self.db = db_session
        self.analyzer = analyzer

    def process_mentions(self, mentions: List[SocialMention]) -> int:
        """Analyze sentiment and ingest mentions into the database."""
        count = 0
        for mention in mentions:
            # Check if exists
            exists = (
                self.db.query(SocialMentionModel)
                .filter(SocialMentionModel.url == mention.url)
                .first()
            )
            if exists:
                continue

            # Use ticker context to decide language (simplistic)
            # If ticker has .VN, try Vietnamese analysis
            is_vn = ".VN" in mention.ticker or any(
                kw in mention.text.lower() for kw in ["tăng", "giảm", "cổ phiếu"]
            )

            sentiment_score = self.analyzer.analyze(mention.text, is_vietnamese=is_vn)

            model = SocialMentionModel(
                ticker_symbol=mention.ticker,
                text=mention.text,
                source=mention.source,
                url=mention.url,
                sentiment_score=sentiment_score,
                engagement_score=mention.score,
                published_at=mention.created_at,
            )
            self.db.add(model)
            count += 1

        try:
            self.db.commit()
            return count
        except Exception as e:
            self.db.rollback()
            logger.error(f"Error ingesting social mentions: {e}")
            return 0


def aggregate_sentiment(db, ticker: str, date: datetime):
    """Aggregate sentiment for a ticker on a specific date."""
    start_of_day = date.replace(hour=0, minute=0, second=0, microsecond=0)
    end_of_day = start_of_day + timedelta(days=1)

    mentions = (
        db.query(SocialMentionModel)
        .filter(
            SocialMentionModel.ticker_symbol == ticker,
            SocialMentionModel.published_at >= start_of_day,
            SocialMentionModel.published_at < end_of_day,
        )
        .all()
    )

    if not mentions:
        return

    avg_score = sum(m.sentiment_score for m in mentions) / len(mentions)

    # Update or create aggregate
    aggregate = (
        db.query(SentimentAggregateModel)
        .filter(
            SentimentAggregateModel.ticker_symbol == ticker,
            SentimentAggregateModel.date == start_of_day,
            SentimentAggregateModel.source_type == "social",
        )
        .first()
    )

    if aggregate:
        aggregate.average_score = avg_score
        aggregate.mention_count = len(mentions)
    else:
        aggregate = SentimentAggregateModel(
            ticker_symbol=ticker,
            average_score=avg_score,
            mention_count=len(mentions),
            source_type="social",
            date=start_of_day,
        )
        db.add(aggregate)

    try:
        db.commit()
    except Exception as e:
        db.rollback()
        logger.error(f"Error aggregating sentiment for {ticker}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Ingest social media sentiment data.")
    parser.add_argument("--tickers", nargs="+", help="Tickers to fetch")
    parser.add_argument("--days", type=int, default=1, help="Days lookback")
    args = parser.parse_args()

    settings = Settings()
    db_manager = DatabaseManager(settings)
    db_manager.create_tables()

    db = db_manager.get_session()
    analyzer = SentimentAnalyzer()
    processor = SocialProcessor(db, analyzer)

    extractors: List[SocialExtractor] = [StockTwitsExtractor()]

    # Initialize Reddit if config present
    reddit_config = settings.social_media.reddit
    if reddit_config and reddit_config.get("client_id"):
        extractors.append(RedditExtractor(reddit_config))

    tickers = args.tickers or [settings.analysis.default_ticker]

    for ticker in tickers:
        logger.info(f"Processing social media for {ticker}...")
        all_mentions = []
        for extractor in extractors:
            try:
                mentions = extractor.fetch_mentions(ticker, days_back=args.days)
                all_mentions.extend(mentions)
            except Exception as e:
                logger.error(f"Extractor {extractor.__class__.__name__} failed for {ticker}: {e}")

        new_count = processor.process_mentions(all_mentions)
        logger.info(f"Ingested {new_count} new mentions for {ticker}")

        # Aggregate sentiment for the lookback period
        for i in range(args.days):
            date = datetime.now() - timedelta(days=i)
            aggregate_sentiment(db, ticker, date)

    db.close()
    logger.info("Social media ingestion complete.")


if __name__ == "__main__":
    main()
