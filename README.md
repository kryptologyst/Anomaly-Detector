# Anomaly Detector

Unsupervised **anomaly detection** using Isolation Forest, Local Outlier Factor, and One-Class SVM.

## Overview

- Three detection methods with configurable contamination rate
- Anomaly score distributions and PCA 2D projections
- Attempts to download real credit card fraud data with fallback generation
- **Streamlit dashboard** with method comparison

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
# CLI: python -m src.main detect --method isolation_forest --contamination 0.1
pytest tests/ -v
```

## Docker

```bash
docker compose up --build
```

## License

MIT
# Anomaly-Detector
