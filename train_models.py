# -*- coding: utf-8 -*-
"""
Financial Risk Text Classification
Models: SVM, Random Forest, LSTM
Features: Multi-source heterogeneous text, TF-IDF + Word Embedding fusion
Cross-validation: TimeSeriesSplit rolling window
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Embedding
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.optimizers import Adam

# -----------------------------
# 1. Load and preprocess dataset
# -----------------------------
# 使用占位示例数据
data = pd.DataFrame({
    "text_financial": ["Financial news example 1", "Financial news example 2", "Financial news example 3"],
    "text_market": ["Market sentiment example 1", "Market sentiment example 2", "Market sentiment example 3"],
    "text_industry": ["Industry dynamics example 1", "Industry dynamics example 2", "Industry dynamics example 3"],
    "label": [1, 0, 1]
})

# 简单文本清理函数
def preprocess_text(text):
    text = text.lower()
    text = ''.join([c for c in text if c.isalnum() or c.isspace()])
    return text

data["text_financial"] = data["text_financial"].apply(preprocess_text)
data["text_market"] = data["text_market"].apply(preprocess_text)
data["text_industry"] = data["text_industry"].apply(preprocess_text)

# -----------------------------
# 2. Feature extraction & fusion
# -----------------------------
# TF-IDF
tfidf_fin = TfidfVectorizer(max_features=500)
tfidf_market = TfidfVectorizer(max_features=500)
tfidf_ind = TfidfVectorizer(max_features=500)

X_fin_tfidf = tfidf_fin.fit_transform(data["text_financial"])
X_market_tfidf = tfidf_market.fit_transform(data["text_market"])
X_ind_tfidf = tfidf_ind.fit_transform(data["text_industry"])

# Word Embedding (Tokenization + padding)
tokenizer = Tokenizer(num_words=1000)
all_texts = data["text_financial"].tolist() + data["text_market"].tolist() + data["text_industry"].tolist()
tokenizer.fit_on_texts(all_texts)

def embed_text(text_series, max_len=50):
    seq = tokenizer.texts_to_sequences(text_series)
    padded = pad_sequences(seq, padding='post', maxlen=max_len)
    return padded

X_fin_emb = embed_text(data["text_financial"])
X_market_emb = embed_text(data["text_market"])
X_ind_emb = embed_text(data["text_industry"])

# 特征加权融合: TF-IDF + Embedding (示例)
X_tfidf_combined = np.hstack([X_fin_tfidf.toarray()*0.4, X_market_tfidf.toarray()*0.35, X_ind_tfidf.toarray()*0.25])
X_emb_combined = np.hstack([X_fin_emb*0.4, X_market_emb*0.35, X_ind_emb*0.25])

# 最终融合特征
X_final = np.hstack([X_tfidf_combined, X_emb_combined])
y = data["label"].values

# -----------------------------
# 3. TimeSeriesSplit rolling window CV
# -----------------------------
tscv = TimeSeriesSplit(n_splits=3)

svm_results = []
rf_results = []
lstm_results = []

for train_index, test_index in tscv.split(X_final):
    X_train, X_test = X_final[train_index], X_final[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # -----------------------------
    # 4a. SVM
    # -----------------------------
    svm_model = SVC(C=1.0, kernel='rbf', gamma='scale', probability=True, random_state=42)
    svm_model.fit(X_train, y_train)
    y_pred_svm = svm_model.predict(X_test)
    svm_results.append((y_test, y_pred_svm))

    # -----------------------------
    # 4b. Random Forest
    # -----------------------------
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42)
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)
    rf_results.append((y_test, y_pred_rf))

    # -----------------------------
    # 4c. LSTM
    # -----------------------------
    # LSTM requires 3D input: (samples, timesteps, features)
    X_train_lstm = np.expand_dims(X_train, axis=2)
    X_test_lstm = np.expand_dims(X_test, axis=2)

    lstm_model = Sequential()
    lstm_model.add(LSTM(32, input_shape=(X_train_lstm.shape[1], X_train_lstm.shape[2])))
    lstm_model.add(Dropout(0.2))
    lstm_model.add(Dense(1, activation='sigmoid'))
    lstm_model.compile(optimizer=Adam(0.001), loss='binary_crossentropy', metrics=['accuracy'])
    lstm_model.fit(X_train_lstm, y_train, epochs=3, batch_size=16, verbose=0)
    y_pred_lstm = (lstm_model.predict(X_test_lstm) > 0.5).astype(int)
    lstm_results.append((y_test, y_pred_lstm))

# -----------------------------
# 5. Evaluation function
# -----------------------------
def evaluate(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "auc": roc_auc_score(y_true, y_pred)
    }

# -----------------------------
# 6. Aggregate results
# -----------------------------
def aggregate_results(results_list):
    metrics_all = {"accuracy":[], "precision":[], "recall":[], "f1":[], "auc":[]}
    for y_true, y_pred in results_list:
        metrics = evaluate(y_true, y_pred)
        for k in metrics_all:
            metrics_all[k].append(metrics[k])
    # 计算平均值
    metrics_mean = {k: np.mean(metrics_all[k]) for k in metrics_all}
    return metrics_mean

svm_final_metrics = aggregate_results(svm_results)
rf_final_metrics = aggregate_results(rf_results)
lstm_final_metrics = aggregate_results(lstm_results)

print("SVM final metrics:", svm_final_metrics)
print("Random Forest final metrics:", rf_final_metrics)
print("LSTM final metrics:", lstm_final_metrics)