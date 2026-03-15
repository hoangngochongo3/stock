"""Script to ingest news articles for specified tickers."""
import argparse
import logging
from typing import List

from src.config.settings import Settings
from src.data.database import DatabaseManager
from src.data.news_extractor import NewsAPIExtractor, NewsExtractor, VnStockExtractor
from src.data.news_processor import NewsProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Ingest news articles for stock analysis.")
    parser.add_argument("--tickers", nargs="+", help="List of tickers to fetch news for")
    parser.add_argument("--days", type=int, default=7, help="Number of days lookback")
    args = parser.parse_args()

    settings = Settings()
    db_manager = DatabaseManager(settings)

    # Create tables if they don't exist
    db_manager.create_tables()

    db = db_manager.get_session()
    processor = NewsProcessor(db)

    # Initialize extractors
    extractors: List[NewsExtractor] = [VnStockExtractor()]

    # Add NewsAPI if key is provided
    # Assuming api_keys is a dict in PipelineConfig (needs to be added)
    pipeline_config = settings.pipeline
    newsapi_key = getattr(pipeline_config, "api_keys", {}).get("newsapi")
    if newsapi_key and newsapi_key != "YOUR_NEWSAPI_KEY_HERE":
        extractors.append(NewsAPIExtractor(newsapi_key))

    tickers = args.tickers or [settings.analysis.default_ticker]

    total_new = 0
    for ticker in tickers:
        logger.info(f"Processing news for {ticker}...")
        all_articles = []
        for extractor in extractors:
            try:
                articles = extractor.fetch_news(ticker=ticker, days_back=args.days)
                all_articles.extend(articles)
            except Exception as e:
                logger.error(f"Extractor {extractor.__class__.__name__} failed for {ticker}: {e}")

        new_count = processor.ingest_articles(all_articles)
        total_new += new_count

    logger.info(f"Ingestion complete. Total new articles: {total_new}")
    db.close()


if __name__ == "__main__":
    main()
