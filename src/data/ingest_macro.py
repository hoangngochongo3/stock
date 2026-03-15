"""Script to ingest macroeconomic indicators."""
import argparse
import logging

from src.config.settings import Settings
from src.data.database import DatabaseManager
from src.data.macro_extractor import VnStockMacroExtractor, YFinanceMacroExtractor
from src.data.models import MacroIndicatorModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Ingest macroeconomic indicators.")
    parser.add_argument("--days", type=int, default=30, help="Days lookback")
    args = parser.parse_args()

    settings = Settings()
    db_manager = DatabaseManager(settings)
    db_manager.create_tables()

    db = db_manager.get_session()

    extractors = [YFinanceMacroExtractor(), VnStockMacroExtractor()]

    total_new = 0
    for extractor in extractors:
        logger.info(f"Running {extractor.__class__.__name__}...")
        try:
            indicators = extractor.fetch_indicators(days_back=args.days)

            for ind in indicators:
                # Check if exists
                exists = (
                    db.query(MacroIndicatorModel)
                    .filter(
                        MacroIndicatorModel.indicator_name == ind.indicator_name,
                        MacroIndicatorModel.date == ind.date,
                    )
                    .first()
                )

                if not exists:
                    model = MacroIndicatorModel(
                        indicator_name=ind.indicator_name,
                        value=ind.value,
                        date=ind.date,
                        source=ind.source,
                    )
                    db.add(model)
                    total_new += 1

            db.commit()
        except Exception as e:
            db.rollback()
            logger.error(f"Extractor {extractor.__class__.__name__} failed: {e}")

    logger.info(f"Ingestion complete. Total new records: {total_new}")
    db.close()


if __name__ == "__main__":
    main()
