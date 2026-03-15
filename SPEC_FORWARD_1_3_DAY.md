# Specification: Forward 1–3 Day Prediction Model (2%+ Rise)

**Version:** 1.0  
**Status:** Spec  
**Coexistence:** This model coexists with the existing same-day prediction model; it does not replace it.

---

## 1. Scope and purpose

### 1.1 Objective

Build a classification model that predicts whether a stock will have a **significant rise of at least 2%** (close-to-close) within the **next 1, 2, or 3 trading days**, using only past and current OHLCV and derived features.

### 1.2 Out of scope

- Predicting exact return magnitude or timing within the window.
- Replacing or changing the existing same-day model (open-to-close move).
- Fundamental or alternative data sources (news, macro) for this model variant.

---

## 2. Requirements

### 2.1 Functional

| ID | Requirement | Priority |
|----|--------------|----------|
| FR1 | The system shall support a configurable **target type**: `same_day` (existing) or `forward`. | Must |
| FR2 | For `target_type=forward`, the system shall support **horizon_days** in {1, 2, 3}. | Must |
| FR3 | The **target variable** shall be binary: 1 if forward close-to-close return ≥ `target_pct` (e.g. 0.02), else 0. | Must |
| FR4 | **Model files** for the forward model shall be stored under a distinct path from the same-day model (e.g. suffix `_forward{H}.pkl`). | Must |
| FR5 | Train and predict shall accept **config and CLI** overrides for `target_type` and `horizon_days`. | Must |
| FR6 | Saved model metadata shall include `target_type`, `horizon_days`, and `target_pct` so prediction interprets the output correctly. | Must |
| FR7 | **Features** shall be strictly past-looking (Lag_* only); no future data as inputs. | Must |
| FR8 | **Short-horizon features** (e.g. 3/5-day rolling return, distance from 5-day high, volume ratio 5-day) shall be available for the forward model. | Should |

### 2.2 Non-functional

| ID | Requirement | Priority |
|----|--------------|----------|
| NFR1 | Default behavior (no new flags) shall remain the **same-day** model; no breaking change. | Must |
| NFR2 | One codebase for both target types; branching only in target creation and path resolution. | Should |

---

## 3. Target variable specification

### 3.1 Definition

- **Forward return (H days):**  
  `fwd_ret_H = (Close_{t+H} / Close_t) - 1`  
  where `Close_t` is the close at time `t` and `Close_{t+H}` is the close H trading days ahead.

- **Binary target:**  
  `Target_t = 1` if `fwd_ret_H >= target_pct` else `0`.  
  `target_pct` is configurable (e.g. 0.02 for 2%).

### 3.2 Strategy options

- **Single horizon (recommended):** One model per H. `Target = 1` iff return from `t` to `t+H` ≥ `target_pct`. Config: `horizon_days = 1 | 2 | 3`.
- **Within-window (optional):** One model. `Target = 1` iff max(Close_{t+1}, Close_{t+2}, Close_{t+3})/Close_t - 1 ≥ `target_pct`. Effect: “2%+ rise sometime in next 3 days.”

### 3.3 Data handling

- **Reference price:** Always **close** at `t` (not open).
- **Row validity:** After computing the target, drop the **last `horizon_days` rows** per symbol (no forward close available). No NaN in the target column used for training.
- **Location:** Target creation in `src/predictor/predictor.py` (extend `create_target()` or add `create_forward_target()`).

---

## 4. Feature specification

### 4.1 Input rule

All model inputs must be **lagged by one period** (e.g. `Lag_*`). At prediction time, the feature vector uses only information known at or before the current close. No use of Close_{t+1}, Close_{t+2}, Close_{t+3} as features.

### 4.2 Existing features (keep)

All current Lag_* features from `src/features/feature_engineering.py` remain valid:

- **Trend:** Lag_Above_SMA20, Lag_MACD, Lag_MACD_Histogram, Lag_MACD_Bullish, Lag_ADX, Lag_ADX_Strong_Trend, Lag_DI_Bullish.
- **Momentum:** Lag_RSI, Lag_RSI_Sweet_Spot, Lag_RSI_Overbought.
- **Volatility:** Lag_BB_Width, Lag_ATR, Lag_ATR_Pct, Lag_ATR_High, Lag_ATR_Low.
- **Volume:** Lag_Vol_Ratio_20, Lag_Vol_Spike, Lag_OBV_Trend, Lag_OBV_Divergence, Lag_Low_Vol.
- **Return:** Lag_Return.

### 4.3 New features (add)

All computed from past data only, then lagged by 1 so they appear as Lag_* in the model.

| Name | Formula / description | Rationale |
|------|------------------------|-----------|
| Return_3d | (Close_t / Close_{t-3}) - 1 | Short-term momentum for 1–3 day horizon. |
| Return_5d | (Close_t / Close_{t-5}) - 1 | Slightly longer momentum. |
| Dist_5d_High | (rolling_5d_high - Close_t) / rolling_5d_high, or normalized in [0,1] vs 5d range | Proximity to recent high (breakout context). |
| Vol_Ratio_5 | Volume_t / SMA(Volume, 5)_t | Recent volume spike vs Vol_Ratio_20. |
| RSI_Change_3 | RSI_t - RSI_{t-3} (or similar) | Short-horizon momentum shift. |

Implementation: add these in `FeatureEngineer.create_features()` and append their names to `features_to_lag` so Lag_* versions are created.

### 4.4 Prohibited

- Using any of Close_{t+1}, Close_{t+2}, Close_{t+3} (or any future data) as **features**. They may be used only to define the **Target**.

---

## 5. Model coexistence

### 5.1 Model types

| Model type | Target definition | Path pattern (example) |
|------------|-------------------|-------------------------|
| Same-day (existing) | Close > Open * (1 + target_pct) same day | `model_{ticker}_{direction}.pkl` |
| Forward H days (new) | Forward return over H days ≥ target_pct | `model_{ticker}_{direction}_forward{H}.pkl` |

### 5.2 Path resolution

- **Function:** `get_model_path(ticker, direction, target_type=None, horizon_days=None)` in `src/config/settings.py`.
- **Behavior:**
  - If `target_type == "forward"` and `horizon_days in (1, 2, 3)`: return `models/model_{ticker}_{direction}_forward{horizon_days}.pkl`.
  - Otherwise: return current same-day path `models/model_{ticker}_{direction}.pkl` (no change to existing callers).

### 5.3 Config

- **File:** `config/config.yaml` (and `src/config/settings.py` dataclass/parsing).
- **New optional keys under `analysis` (or a `prediction` section):**
  - `target_type`: `"same_day"` (default) | `"forward"`.
  - `horizon_days`: `1` | `2` | `3` (used only when `target_type: "forward"`).
- **Existing:** `target_pct` (e.g. 0.02) and `target_direction` unchanged; used for both same-day and forward targets.

### 5.4 CLI

- **Train:**
  - New options: `--target-type {same_day|forward}`, `--horizon-days {1|2|3}`.
  - Default: same-day (no new args).
  - Example: `python main.py train --ticker TCB.VN --target-type forward --horizon-days 3`.
- **Predict:**
  - User may pass `--model-path` to load any saved model (same-day or forward).
  - Optional: `--target-type forward --horizon-days 3` to auto-resolve forward model path when not using `--model-path`.

### 5.5 Metadata

Saved pickle must include:

- `target_type`: `"same_day"` or `"forward"`.
- `horizon_days`: int (for forward only).
- `target_pct`: float.
- `direction`: str (e.g. `"increase"`).
- Existing fields: `ticker`/`tickers`, `trained_date`, `n_samples`, `n_features`, `distribution`, etc.

---

## 6. Interfaces

### 6.1 Predictor (`src/predictor/predictor.py`)

- **create_target(df, target_pct, direction, target_type=None, horizon_days=None)**  
  - If `target_type == "forward"` and `horizon_days` in (1,2,3): compute forward return, binary target, drop last `horizon_days` rows per symbol.  
  - Else: current same-day target logic (no change).

- **train_and_save / train_batch**  
  - Accept `target_type` and `horizon_days` (from config or CLI).  
  - Call `get_model_path(..., target_type=..., horizon_days=...)`.  
  - Call `create_target(..., target_type=..., horizon_days=...)`.  
  - Save metadata including `target_type`, `horizon_days`, `target_pct`.

### 6.2 Settings (`src/config/settings.py`)

- **AnalysisConfig (or equivalent):** Optional fields `target_type: str = "same_day"`, `horizon_days: Optional[int] = None`.
- **get_model_path(ticker, direction, target_type=None, horizon_days=None):** Return path with `_forward{H}` suffix when forward; else current same-day path.

### 6.3 Feature engineering (`src/features/feature_engineering.py`)

- **create_features(df):** Add Return_3d, Return_5d, Dist_5d_High, Vol_Ratio_5, RSI_Change_3 (or equivalent); add their names to `features_to_lag`. No change to feature set for same-day model (same features, optional use).

### 6.4 Main entrypoints (`main.py`)

- **Train:** Parse `--target-type`, `--horizon-days`; pass into predictor and path resolution; default = same-day.
- **Predict:** If `--model-path` given, load it; else optional resolution via `--target-type forward --horizon-days 3`. Use metadata for logging/interpretation (e.g. “probability of ≥2% rise in next H days”).

---

## 7. Data flow

1. **Load OHLCV** (per ticker or batch).
2. **Create features** (`FeatureEngineer.create_features`) — includes new short-horizon features and existing Lag_*.
3. **Create target** (`create_target` with `target_type`, `horizon_days`, `target_pct`, `direction`). For forward: compute fwd_ret_H, assign Target, drop last H rows per symbol.
4. **Train** (e.g. RandomForest) on Lag_* features and Target; save model and metadata (including `target_type`, `horizon_days`, `target_pct`) to path from `get_model_path(..., target_type, horizon_days)`.
5. **Predict:** Load model and metadata; compute same Lag_* from latest data; output probability and optional interpretation from metadata.

---

## 8. Constraints and validation

- **Horizon_days:** Only 1, 2, or 3 when `target_type=forward`; otherwise ignore or default.
- **No future leak:** Features must not use any future rows; target may use future closes only for labels.
- **Backward compatibility:** Omission of `target_type` and `horizon_days` in config and CLI must yield current same-day behavior and paths.

---

## 9. Document history

| Version | Date | Change |
|---------|------|--------|
| 1.0 | — | Initial spec: forward 1–3 day model, coexistence, features, config, CLI. |
