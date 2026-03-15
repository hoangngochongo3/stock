"""Sentiment analysis module for financial text."""
import logging

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

logger = logging.getLogger(__name__)


class SentimentAnalyzer:
    """Analyzes sentiment for English and Vietnamese financial text."""

    def __init__(self):
        self.vader = SentimentIntensityAnalyzer()
        # Basic Vietnamese financial lexicon
        self.vn_lexicon = {
            "tăng": 0.5,
            "giảm": -0.5,
            "mua": 0.6,
            "bán": -0.6,
            "lời": 0.4,
            "lỗ": -0.4,
            "tốt": 0.4,
            "xấu": -0.4,
            "trần": 0.8,
            "sàn": -0.8,
            "khả quan": 0.5,
            "kém": -0.4,
            "đột phá": 0.7,
            "rủi ro": -0.5,
            "triển vọng": 0.5,
            "áp lực": -0.3,
            "hồi phục": 0.4,
            "đi ngang": 0.0,
            "tích cực": 0.6,
            "tiêu cực": -0.6,
        }

    def analyze_english(self, text: str) -> float:
        """Analyze sentiment of English text using VADER."""
        if not text:
            return 0.0
        scores = self.vader.polarity_scores(text)
        return float(scores["compound"])

    def analyze_vietnamese(self, text: str) -> float:
        """Basic rule-based sentiment analysis for Vietnamese text."""
        if not text:
            return 0.0

        text = text.lower()
        score = 0.0
        count = 0

        for word, val in self.vn_lexicon.items():
            if word in text:
                score += val
                count += 1

        if count == 0:
            return 0.0

        # Normalize to [-1, 1] range
        avg_score = score / count
        return max(min(avg_score, 1.0), -1.0)

    def analyze(self, text: str, is_vietnamese: bool = False) -> float:
        """Unified sentiment analysis interface."""
        if is_vietnamese:
            return self.analyze_vietnamese(text)
        return self.analyze_english(text)
