"""Tests for feature engineering module."""
import pytest
import pandas as pd
import numpy as np

from src.features.feature_engineering import FeatureEngineer


class TestFeatureEngineer:
    """Test cases for FeatureEngineer class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample OHLCV data."""
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        return pd.DataFrame({
            'Date': dates,
            'Open': np.random.uniform(100, 110, 100),
            'High': np.random.uniform(110, 120, 100),
            'Low': np.random.uniform(90, 100, 100),
            'Close': np.random.uniform(100, 110, 100),
            'Volume': np.random.uniform(1000, 5000, 100)
        })
    
    def test_init(self):
        """Test FeatureEngineer initialization."""
        engineer = FeatureEngineer()
        assert engineer.sma_short == 20
        assert engineer.rsi_length == 14
    
    def test_create_features(self, sample_data):
        """Test feature creation."""
        engineer = FeatureEngineer()
        result = engineer.create_features(sample_data)
        
        # Check that features are created
        assert 'SMA_20' in result.columns
        assert 'RSI' in result.columns
        assert 'Lag_RSI' in result.columns
        
        # Check that NaN rows are removed
        assert result.isna().sum().sum() == 0
    
    def test_get_feature_columns(self, sample_data):
        """Test getting feature columns."""
        engineer = FeatureEngineer()
        df = engineer.create_features(sample_data)
        feature_cols = engineer.get_feature_columns(df)
        
        assert len(feature_cols) > 0
        assert all(col.startswith('Lag_') for col in feature_cols)
