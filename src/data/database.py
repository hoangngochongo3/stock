"""Database connection and session management."""
import logging

from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import Session, sessionmaker

from src.config.settings import Settings

logger = logging.getLogger(__name__)
Base = declarative_base()


class DatabaseManager:
    """Manages database connections and sessions."""

    def __init__(self, settings: Settings):
        self.settings = settings.database
        self.engine = self._create_engine()
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)

    def _create_engine(self):
        """Create SQLAlchemy engine."""
        db_url = (
            f"postgresql://{self.settings.user}:{self.settings.password}@"
            f"{self.settings.host}:{self.settings.port}/{self.settings.name}"
        )
        try:
            return create_engine(db_url)
        except Exception as e:
            logger.error(f"Failed to create database engine: {e}")
            raise

    def get_session(self) -> Session:
        """Get a new database session."""
        return self.SessionLocal()

    def create_tables(self):
        """Create all tables defined in the Base."""
        try:
            Base.metadata.create_all(bind=self.engine)
            logger.info("Database tables created successfully")
        except Exception as e:
            logger.error(f"Failed to create tables: {e}")
            raise


def get_db(settings: Settings):
    """Dependency to get database session."""
    db_manager = DatabaseManager(settings)
    db = db_manager.get_session()
    try:
        yield db
    finally:
        db.close()
