# Stock Analysis

A Python application that predicts strong stock price movements using machine learning, technical indicators, volatility, volume, and cycle rhythm analysis. Designed for Vietnamese market tickers (e.g. `TCB.VN`).

---

## Features

- **ML prediction** — Random Forest classifier for strong price moves (configurable threshold and direction: increase/decrease).
- **Technical indicators** — SMA, RSI, Bollinger Bands, volume spikes, lagged features; optional volatility-based features.
- **Volatility analysis** — Average price range (yearly/monthly), risk level, expected daily/weekly move.
- **Volume analysis** — Volume vs 20-day MA, spikes, low volume, trend.
- **Cycle rhythm** — Price cycle detection, timing, best months; validation via Monte Carlo.
- **Investment analysis** — Combines ML, volatility, cycle, and volume into rankings and BUY/HOLD/WATCH/SELL; optional webhook push.
- **Config & CLI** — YAML config, CLI subcommands, logging, model persistence.

---

## Requirements

- **Python** 3.8+
- **Dependencies** — See `requirements.txt` (pandas, numpy, scikit-learn, yfinance, vnstock, PyYAML, etc.).
- **Network** — Required for fetching price data.

---

## Installation

**Production**

```bash
git clone <repo-url>
cd stock_analysis
pip install -r requirements.txt
```

**Development** (tests, lint, format)

See [DEV_SETUP.md](DEV_SETUP.md). Quick:

```bash
./setup.sh          # macOS/Linux
# or
setup.bat           # Windows
# or
python -m venv venv && source venv/bin/activate
pip install -r requirements-dev.txt
```

---

## Configuration

Edit `config/config.yaml` to set:

| Section | Purpose |
|--------|--------|
| `analysis` | `default_ticker`, `start_date`, `target_pct`, `target_direction`, `volatility_tickers` (list used when no `--ticker`/`--tickers` given) |
| `model` | `n_estimators`, `random_state`, `top_features` |
| `features` | `sma_short`, `sma_long`, `rsi_length`, `rsi_oversold`, `bb_length`, `vol_spike_threshold`, `vol_low_threshold` |
| `paths` | `models_dir`, `logs_dir`, `data_cache_dir` |
| `logging` | `level`, `format`, `file` |

---

## Usage

Entry point: `main.py`. All commands use config defaults for tickers/dates when options are omitted.

### 1. Train

Train a model for one ticker, multiple tickers, or all `volatility_tickers` from config.

```bash
# Single ticker
python main.py train --ticker TCB.VN

# Batch tickers
python main.py train --tickers TCB.VN,VCB.VN,VNM.VN

# All config default tickers (no ticker arg)
python main.py train
```

Options: `--target-pct`, `--direction` (increase|decrease), `--model-path`, `--no-volatility` (disable volatility features).

### 2. Predict

Run ML prediction (single ticker: detailed output; multiple: ranked table). Uses batch or single-ticker model by path/ticker count.

```bash
python main.py predict --ticker TCB.VN
python main.py predict --tickers TCB.VN,VCB.VN
python main.py predict
```

Options: `--model-path`, `--direction`, `--no-volatility`. Batch results can be written to `data_cache/prediction_results.csv`.

### 3. Volatility

Average price volatility (yearly and monthly). Tickers from config or `--tickers`.

```bash
python main.py volatility
python main.py volatility --tickers TCB.VN,VCB.VN --start-date 2023-01-01
```

Options: `--start-date`, `--no-save` (skip CSV). With save: `data_cache/monthly_volatility.csv`, `yearly_volatility.csv`.

### 4. Volume

Volume patterns and unusual activity. Tickers from config or `--tickers`.

```bash
python main.py volume
python main.py volume --tickers TCB.VN,VCB.VN --days 60
```

Options: `--start-date`, `--days`, `--no-save`. With save: `data_cache/volume_daily.csv`, `volume_summary.csv`.

### 5. Invest

Combined investment analysis: ML + volatility + cycle rhythm + volume. Outputs rankings, predicted next price, confidence, and action (BUY/HOLD/WATCH/SELL). Single ticker: full report; multiple: comparative table and optional CSV + webhook.

```bash
python main.py invest --ticker TCB.VN
python main.py invest --tickers TCB.VN,VCB.VN,VNM.VN --days 5 --limit 10
python main.py invest
```

Options: `--days` (prediction horizon), `--limit` (top N), `--start-date`, `--model-path`, `--no-ml`, `--no-cycles`, `--no-volume`, `--no-save`, `--webhook`, `--webhook-url`, `--webhook-user`, `--webhook-pass`. With save: `data_cache/investment_summary.csv`, `investment_rankings.csv`.

### 6. Cycle

Price cycle rhythm: cycle stats, best months, filter/group by month, validation.

```bash
python main.py cycle
python main.py cycle --tickers TCB.VN,VCB.VN --min-gain 5.0 --reversal 3.0
python main.py cycle --filter-month 10
python main.py cycle --group-by-month
python main.py cycle --validate --simulations 100
```

Options: `--start-date`, `--min-gain`, `--reversal`, `--filter-month` (1–12), `--group-by-month`, `--validate`, `--simulations`, `--no-save`. With save: `data_cache/cycle_summary.csv`, `cycle_details.csv`, etc.

### 7. Factors (CLI)

Score and rank stocks by technical factors only (no ML model). Output: ngay, ma, tin_hieu, diem, gia, yeu_to, etc.

```bash
python main.py factors
python main.py factors --tickers TCB.VN,VCB.VN,VNM.VN
python main.py factors --no-save
```

Options: `--tickers`, `--no-save`. With save: `data_cache/factor_rankings.csv`.

### 8. Factors API (PROD)

HTTP API for factor ranking, deployable separately in production.

```bash
# Install (includes FastAPI, uvicorn)
pip install -r requirements.txt

# Run (from project root)
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
# or
python -m src.api.run
```

**Endpoints**

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Service info |
| GET | `/health` | Health check |
| GET | `/factors/rank` | Factor rankings (optional query: `?tickers=ACB.VN,TCB.VN`) |
| POST | `/factors/rank` | Factor rankings (body: `{"tickers": ["ACB.VN", "TCB.VN"]}` or `{}` for config default) |

**Production**

- Set `STOCK_ANALYSIS_CONFIG` to the path of your `config.yaml` (e.g. `/etc/stock_analysis/config.yaml`).
- Use `HOST` and `PORT` env vars when running `python -m src.api.run` (default: `0.0.0.0`, `8000`).
- OpenAPI docs: `http://<host>:8000/docs`.

---

## Project structure

```
stock_analysis/
├── config/
│   └── config.yaml
├── src/
│   ├── config/
│   │   └── settings.py
│   ├── data/
│   │   ├── data_fetcher.py
│   │   ├── database.py
│   │   ├── ingest_*.py, *_extractor.py, news_processor.py, sentiment_analyzer.py, ...
│   │   └── models.py, schemas.py
│   ├── api/
│   │   ├── app.py          # Factors API (FastAPI)
│   │   └── run.py          # PROD run entrypoint
│   ├── features/
│   │   ├── feature_engineering.py
│   │   ├── factor_scoring.py   # Factor ranking (no ML)
│   │   ├── volatility_analysis.py
│   │   ├── volume_analysis.py
│   │   └── cycle_analysis.py
│   ├── models/
│   │   └── model_trainer.py
│   ├── predictor/
│   │   └── predictor.py
│   └── utils/
│       └── logger.py
├── models/              # Saved .pkl models (created on first train)
├── logs/                # stock_analysis.log (created on first run)
├── data_cache/          # CSV outputs (volatility, volume, invest, cycle, predictions)
├── main.py
├── requirements.txt
├── requirements-dev.txt
├── DEV_SETUP.md
└── README.md
```

---

## How it works

1. **Data** — Historical OHLCV from yfinance/vnstock.
2. **Features** — Technical indicators and optional volatility features.
3. **Target** — Binary: strong move up/down above `target_pct` in config.
4. **Model** — Random Forest; feature importance and persistence via `ModelTrainer`.
5. **Prediction** — Score 0–1 and signal HIGH/NEUTRAL/LOW; optional volatility/risk summary.
6. **Invest** — Merges ML score, volatility, cycle timing, and volume into a combined score and action.

---

## Outputs

- **Train**: Top N key factors (feature importance), model path.
- **Predict**: ML score, signal, volatility/risk summary (if not `--no-volatility`); batch: ranked table and optional CSV.
- **Invest**: Rankings, predicted next price, confidence, action; optional CSV and webhook payload.
- **Logs**: Console (INFO+) and `logs/stock_analysis.log` (level from config).

---

## Error handling

The app handles invalid tickers, missing data, network errors, missing model files, and config load errors with clear messages and non-zero exit where appropriate.

---

## Development

- **Setup**: [DEV_SETUP.md](DEV_SETUP.md)
- **Make**: `make format`, `make lint`, `make test`, `make check`, `make clean`
- **Tools**: pytest, black, isort, flake8, pylint, mypy, pre-commit

---

## Disclaimer

This project is for education and research. Predictions are based on historical patterns and are not financial advice. Validate with your own analysis and risk tolerance.
