"""Configuration management for stock analysis application."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class ModelConfig:
    """Model training configuration."""

    n_estimators: int = 100
    random_state: int = 42
    top_features: int = 10


@dataclass
class AnalysisConfig:
    """Analysis parameters."""

    default_ticker: str = "TCB.VN"
    start_date: str = "2022-01-01"
    target_pct: float = 0.02
    target_direction: str = "increase"
    volatility_tickers: List[str] = field(default_factory=list)


@dataclass
class FeatureConfig:
    """Feature engineering parameters."""

    sma_short: int = 20
    sma_long: int = 50
    rsi_length: int = 14
    rsi_oversold: int = 30
    bb_length: int = 20
    vol_spike_threshold: float = 1.5
    vol_low_threshold: float = 0.7


@dataclass
class PathConfig:
    """Path configuration."""

    models_dir: str = "models"
    logs_dir: str = "logs"
    data_cache_dir: str = "data_cache"


@dataclass
class DatabaseConfig:
    """Database configuration."""

    host: str = "localhost"
    port: int = 5432
    name: str = "stock_analysis"
    user: str = "postgres"
    password: str = "password"
    use_timescaledb: bool = True


@dataclass
class PipelineConfig:
    """Data pipeline configuration."""

    update_frequency: Optional[Dict[str, int]] = None
    batch_size: int = 100
    retry_attempts: int = 3
    retry_backoff: int = 2
    api_keys: Optional[Dict[str, str]] = None

    def __post_init__(self):
        if self.update_frequency is None:
            self.update_frequency = {"news": 6, "macro": 24, "fundamentals": 168}


@dataclass
class SocialMediaConfig:
    """Social media configuration."""

    reddit: Optional[Dict[str, Any]] = None
    stocktwits: Optional[Dict[str, Any]] = None
    twitter: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if self.reddit is None:
            self.reddit = {
                "client_id": "",
                "client_secret": "",
                "user_agent": "stock-analysis-v1",
                "subreddits": ["stocks", "investing", "wallstreetbets"],
            }
        if self.stocktwits is None:
            self.stocktwits = {"api_key": ""}
        if self.twitter is None:
            self.twitter = {"bearer_token": ""}


class Settings:
    """Application settings manager."""

    def __init__(self, config_path: Optional[Path] = None):
        """Initialize settings from config file or use defaults."""
        self.config_path = config_path or self._find_config_file()
        self.config = self._load_config()

        # Initialize configuration objects
        self.model = ModelConfig(**self.config.get("model", {}))
        self.analysis = AnalysisConfig(**self.config.get("analysis", {}))
        self.features = FeatureConfig(**self.config.get("features", {}))
        self.paths = PathConfig(**self.config.get("paths", {}))
        self.database = DatabaseConfig(**self.config.get("database", {}))
        self.pipeline = PipelineConfig(**self.config.get("pipeline", {}))
        self.social_media = SocialMediaConfig(**self.config.get("social_media", {}))

        # Ensure directories exist
        self._ensure_directories()

    def _find_config_file(self) -> Path:
        """Find config file in project root."""
        current = Path(__file__).parent
        while current != current.parent:
            config_file = current / "config" / "config.yaml"
            if config_file.exists():
                return config_file
            current = current.parent

        # Fallback to default location
        return Path(__file__).parent.parent.parent / "config" / "config.yaml"

    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if self.config_path.exists():
            with open(self.config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}

    def _ensure_directories(self):
        """Create necessary directories if they don't exist."""
        base_path = self.config_path.parent.parent
        for dir_name in [self.paths.models_dir, self.paths.logs_dir, self.paths.data_cache_dir]:
            dir_path = base_path / dir_name
            dir_path.mkdir(parents=True, exist_ok=True)

    def get_model_path(self, ticker: str, direction: Optional[str] = None) -> Path:
        """Get path for saved model file."""
        base_path = self.config_path.parent.parent
        safe_ticker = ticker.replace(".", "_").replace("/", "_")
        dir_suffix = f"_{direction}" if direction else ""
        return base_path / self.paths.models_dir / f"model_{safe_ticker}{dir_suffix}.pkl"

    def get_log_file(self) -> Path:
        """Get path for log file."""
        base_path = self.config_path.parent.parent
        log_file = self.config.get("logging", {}).get("file", "logs/app.log")
        return base_path / str(log_file)
