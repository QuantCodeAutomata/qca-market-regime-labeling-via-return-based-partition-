# Market Regime Labeling via Return-Based and Volatility-Based Partition Algorithms

## Overview

This repository implements a complete market regime labeling and classification pipeline for the S&P 500 index, based on the paper's methodology for constructing deterministic regime labels and training combined TS+NLP classification models.

## Experiments

| Exp | Title | Description |
|-----|-------|-------------|
| 1 | Return-Based Partition (RB) | ACR-based regime labels (RB-4, RB-6) for Jan 1990–Jul 2024 |
| 2 | Volatility-Based Partition (VB) | Volatility+KMeans regime labels (VB-4, VB-6) for Jan 2010–Jul 2024 |
| 3 | News Scoring Model | Binary classifier for market-moving news (all-MiniLM-L6-v2) |
| 4 | TS Baseline Model | LSTM + 4-layer GeLU network for regime classification |
| 5 | NLP Probability Model | FinBERT-based regime classifier from news |
| 6 | Scaler + Combined TS+NLP | Adaptive weight combination of TS and NLP predictions |

## Repository Structure

```
data/           # Data loading scripts and cached CSVs
src/            # Core implementations
  regime_labels.py    # Exp1 & Exp2 labeling algorithms
  ts_model.py         # Exp4 LSTM time-series model
  nlp_model.py        # Exp5 FinBERT NLP model
  scaler_model.py     # Exp6 Scaler model
  scoring_model.py    # Exp3 news scoring model
  news_utils.py       # News data utilities
exp/            # Experiment runner scripts
tests/          # pytest tests
results/        # Saved artifacts and RESULTS.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Running Experiments

```bash
# Run all experiments in sequence
python exp/run_exp1.py   # Return-Based labels
python exp/run_exp2.py   # Volatility-Based labels
python exp/run_exp3.py   # News scoring model
python exp/run_exp4.py   # TS baseline model
python exp/run_exp5.py   # NLP probability model
python exp/run_exp6.py   # Scaler + combined evaluation
```

## Running Tests

```bash
pytest tests/ -v
```

## Key Results

See [results/RESULTS.md](results/RESULTS.md) for full experiment results and metrics.

## Data Sources

- **S&P 500 Price Data**: Yahoo Finance (`^GSPC`), monthly and daily frequency
- **News Data**: GDELT Project (publicly available), filtered for financial news

## Environment Variables

```bash
export MASSIVE_TOKEN=your_massive_api_key  # Optional: for Massive API
```

## Dependencies

See `requirements.txt` for full dependency list.
