# Repository: Market Regime Labeling & Classification

## Overview
This repository implements a complete market regime labeling and classification pipeline for the S&P 500, covering:
- **Exp1**: Return-Based Partition Algorithm (RB-4, RB-6 labels) — Jan 1990 to Jul 2024
- **Exp2**: Volatility-Based Partition Algorithm (VB-4, VB-6 labels) — Jan 2010 to Jul 2024
- **Exp3**: News Scoring Dataset construction and scoring model training
- **Exp4**: Time-Series LSTM baseline model
- **Exp5**: NLP FinBERT probability model
- **Exp6**: Scaler model combining TS + NLP predictions

## Key Design Decisions
- Data downloaded via `yfinance` (ticker `^GSPC`), monthly and daily frequencies
- ACR formula uses 3-month future look-ahead (permissible for labeling only, not prediction)
- Local extrema detected with symmetric window k∈{1,2,3} (order=3 in scipy.signal.argrelextrema)
- Regime labels are integers (numpy int32), no floats
- Random seed: `np.random.seed(42)` and `torch.manual_seed(42)` throughout
- Train/test split: 80/20 random (shuffle=True, random_state=42) on Jan 2019–Jan 2024 evaluation period
- Adagrad optimizer: lr=5e-3, weight_decay=1e-2 for all neural models

## Directory Structure
```
data/           # Data loading scripts and cached CSVs
src/            # Core implementations (algorithms, models)
  regime_labels.py    # Exp1 & Exp2 labeling algorithms
  ts_model.py         # Exp4 LSTM time-series model
  nlp_model.py        # Exp5 FinBERT NLP model
  scaler_model.py     # Exp6 Scaler combining TS+NLP
  scoring_model.py    # Exp3 news scoring model
  news_utils.py       # News data utilities
exp/            # Experiment runner scripts
  run_exp1.py, run_exp2.py, run_exp3.py, run_exp4.py, run_exp5.py, run_exp6.py
tests/          # pytest tests
results/        # Saved artifacts, RESULTS.md
```

## Library Usage
- `sklearn.linear_model.LinearRegression` — segment OLS regression (Context7 confirmed)
- `sklearn.cluster.KMeans` — within-segment clustering (Context7 confirmed)
- `sklearn.metrics.silhouette_score` — cluster quality (Context7 confirmed)
- `scipy.signal.argrelextrema` — local extrema detection (Context7 confirmed)
- `torch.nn.LSTM` + `nn.GELU` — TS model backbone (Context7 confirmed)
- `transformers.AutoModelForSequenceClassification` — FinBERT models (Context7 confirmed)
- `sentence_transformers.SentenceTransformer` — all-MiniLM-L6-v2 embeddings (Context7 confirmed)

## Important Notes
- ACR index 0 in the ACR array corresponds to monthly index 2 in the full monthly series
- VB labels cover Jan 2010–Jul 2024 (M≈174 months); RB labels cover Jan 1990–Jul 2024 (T=414 months)
- Scoring model uses Adagrad with pos_weight for class imbalance
- FinBERT selector threshold: max(p_pos, p_neg) > 0.7
- Empty news months: P_{2,t} = uniform(1/S)
- All results saved to results/ directory; metrics in results/RESULTS.md
