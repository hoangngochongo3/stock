"""
Factors API – production-ready HTTP API for factor ranking.

Run with: uvicorn src.api.app:app --host 0.0.0.0 --port 8000
Config: set STOCK_ANALYSIS_CONFIG to path to config.yaml for PROD (optional).
"""
import os
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.config.settings import Settings
from src.features.factor_scoring import run_factor_ranking

# Optional: config path for PROD (e.g. /etc/stock_analysis/config.yaml)
_CONFIG_PATH_ENV = "STOCK_ANALYSIS_CONFIG"


def _get_settings() -> Settings:
    """Load settings; use STOCK_ANALYSIS_CONFIG if set (for PROD)."""
    config_path = os.environ.get(_CONFIG_PATH_ENV)
    if config_path and Path(config_path).exists():
        return Settings(config_path=Path(config_path))
    return Settings()


app = FastAPI(
    title="Stock Analysis Factors API",
    description="Factor-only ranking: score and rank stocks by technical factors (no ML model).",
    version="1.0.0",
)


class FactorsRankRequest(BaseModel):
    """Request body for POST /factors/rank."""

    tickers: Optional[List[str]] = None
    """Ticker symbols (e.g. ACB.VN, TCB.VN). If omitted, config volatility_tickers are used."""


@app.get("/")
async def root():
    """Root: service info."""
    return {
        "service": "Stock Analysis Factors API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "factors": "/factors/rank",
    }


@app.get("/health")
async def health():
    """Health check for load balancers and orchestration."""
    return {"status": "ok"}


@app.get("/factors/rank")
async def get_factors_rank(
    tickers: Optional[str] = Query(
        None,
        description="Comma-separated tickers (e.g. ACB.VN,TCB.VN). If omitted, config default is used.",
    ),
):
    """
    GET factor rankings. Optional query: tickers=ACB.VN,TCB.VN.
    Uses config volatility_tickers when tickers not provided.
    """
    settings = _get_settings()
    ticker_list = None
    if tickers:
        ticker_list = [t.strip() for t in tickers.split(",") if t.strip()]
    result = run_factor_ranking(settings, tickers=ticker_list)
    if result.get("error"):
        return JSONResponse(
            status_code=400,
            content={"error": result["error"], "rankings": [], "run_date": result["run_date"]},
        )
    return result


@app.post("/factors/rank")
async def post_factors_rank(body: FactorsRankRequest):
    """
    POST factor rankings. Body: {"tickers": ["ACB.VN", "TCB.VN"]} or {} for config default.
    """
    settings = _get_settings()
    result = run_factor_ranking(settings, tickers=body.tickers)
    if result.get("error"):
        return JSONResponse(
            status_code=400,
            content={"error": result["error"], "rankings": [], "run_date": result["run_date"]},
        )
    return result
