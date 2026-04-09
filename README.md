# Financial Risk Prediction using Multi-Source Text Data

## Project Overview
This repository contains the implementation of a financial risk prediction model for enterprises, based on multi-source heterogeneous text data (financial news, market sentiment, industry updates). The model integrates TF-IDF and word embedding hybrid feature representations, and implements **SVM, Random Forest (RF), and LSTM** models with time-series rolling window cross-validation (TimeSeriesSplit) for performance evaluation. The design emphasizes high-risk sample detection, feature importance interpretability, and model transparency.

## Features
- **Multi-source text feature fusion**: Combines TF-IDF and word embeddings with weighted fusion to enhance information capture from different text sources.
- **Time-series cross-validation**: Uses TimeSeriesSplit to prevent temporal data leakage.
- **Multi-model training**: Supports SVM, RF, and LSTM training and prediction.
- **Performance evaluation**: Computes Accuracy, Precision, Recall, F1-score, and AUC, supporting statistical significance analysis.
- **Feature interpretability analysis**: Supports SHAP values and permutation importance for understanding feature contributions.

## Installation
Recommended: Python 3.8+, with a virtual environment:

```bash
# Create virtual environment (optional)
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install numpy pandas scikit-learn tensorflow
