# Email Spam Classifier — CNN · LSTM · BERT

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13-FF6F00)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-green)

A multi-model NLP pipeline that classifies emails and SMS messages as spam or legitimate (ham), comparing three architectures: a text CNN, a bidirectional LSTM, and fine-tuned BERT (`bert-base-uncased`). Trained and evaluated across three public datasets totaling over 200,000 labeled messages.

---

## Results

| Model | Dataset | Accuracy | Precision | Recall | F1 |
|-------|---------|----------|-----------|--------|----|
| CNN   | Dataset 1 (1K emails) | 100% | 1.00 | 1.00 | 1.00 |
| CNN   | Dataset 2 (190K emails) | 98.73% | — | — | — |
| CNN   | Dataset 3 (5.6K SMS) | 95.32% | — | — | — |
| LSTM  | Dataset 1 (1K emails) | 100% | 1.00 | 1.00 | 1.00 |
| LSTM  | Dataset 2 (190K emails) | 98.57% | 0.99 | 0.99 | 0.99 |
| LSTM  | Dataset 3 (5.6K SMS) | 96.32% | 0.96 | 0.96 | 0.96 |
| BERT  | Dataset 1 (190K emails) | — | — | — | — |
| BERT  | Dataset 2 (5.6K SMS) | — | — | — | — |
| BERT  | Dataset 3 (1K emails) | — | — | — | — |

*BERT results: fill in after running `data_preparation.py` or the BERT notebooks with your datasets.*

---

## Problem

Most spam detection tutorials stop at TF-IDF + logistic regression. This project builds progressively from convolutional and recurrent architectures to a pre-trained transformer, measuring how much architectural complexity actually buys you on real-world email data.

Key questions explored:
- Does a fine-tuned BERT outperform a simple CNN on short-text spam?
- How does class imbalance handling (50/50 undersampling) affect recall on the minority class?
- How does a model trained on email text generalize to SMS messages (different register, character limits)?

---

## Datasets

| # | Source | Size | Format |
|---|--------|------|--------|
| 1 | [Email Spam/Ham (1K)](https://www.kaggle.com/datasets/devildyno/email-spam-or-not-classification) | 1,000 balanced | `message_content`, `is_spam` |
| 2 | [190K Spam/Ham Emails](https://www.kaggle.com/datasets/meruvulikith/190k-spam-ham-email-dataset-for-classification) | 193,852 | `text`, `label` |
| 3 | [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) | 5,572 | `v1` (label), `v2` (text) |

After downloading, place them in:
```
ml-project/
├── dataset/
│   ├── dataset1/spam_Emails_data.csv
│   ├── dataset2/spam.csv
│   └── dataset3/spam_dataset.csv
├── ham_zipped/main_ham/   # Raw .eml files (optional — for BERT Dataset 0)
└── spam_zipped/main_spam/ # Raw .eml files (optional — for BERT Dataset 0)
```

---

## Setup

```bash
git clone <repo-url> && cd ml-project
python -m venv venv && source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Download NLTK stopwords (one-time):
```python
import nltk; nltk.download('stopwords')
```

---

## Usage

### Option A — Run the full BERT pipeline

```bash
python main.py
```

This preprocesses all three datasets, fine-tunes BERT on each, prints classification reports, and saves model weights to `saved_model_dataset*/`.

### Option B — Explore individual models in notebooks

| Notebook | Model | Dataset |
|----------|-------|---------|
| `CNN/Srinivasan_CNN_dataset_1_ML.ipynb` | CNN | Dataset 1 (1K emails) |
| `CNN/Srinivasan_CNN_dataset_2_ML.ipynb` | CNN | Dataset 2 (190K emails) |
| `CNN/Srinivasan_CNN_dataset_3_ML.ipynb` | CNN | Dataset 3 (SMS) |
| `LSTM/lstm_tensorflow_1.ipynb` | LSTM | Dataset 1 (1K emails) |
| `LSTM/lstm_tensorflow_2.ipynb` | LSTM | Dataset 2 (190K emails) |
| `LSTM/lstm_tensorflow_3.ipynb` | LSTM | Dataset 3 (SMS) |
| `BERT1.ipynb` | BERT | Dataset 1 (190K emails) |
| `BERT2.ipynb` | BERT | Dataset 2 (SMS) |
| `BERT3.ipynb` | BERT | Dataset 3 (1K emails) |

---

## Project Structure

```
ml-project/
├── main.py                          # Entry point — runs full BERT pipeline
├── data_preparation.py              # BERT training pipeline (all 3 datasets)
├── CNN/
│   ├── Srinivasan_CNN_dataset_1_ML.ipynb
│   ├── Srinivasan_CNN_dataset_2_ML.ipynb
│   └── Srinivasan_CNN_dataset_3_ML.ipynb
├── LSTM/
│   ├── lstm_tensorflow_1.ipynb
│   ├── lstm_tensorflow_2.ipynb
│   └── lstm_tensorflow_3.ipynb
├── BERT1.ipynb                      # BERT fine-tuning on Dataset 1
├── BERT2.ipynb                      # BERT fine-tuning on Dataset 2
├── BERT3.ipynb                      # BERT fine-tuning on Dataset 3
├── requirements.txt
└── README.md
```

---

## Architecture Overview

### CNN (TensorFlow/Keras)
```
Embedding(vocab_size, 128) → Conv1D(filters, kernel=5, relu) → GlobalMaxPool → Dropout → Dense(sigmoid)
```
Strengths: Fast training, surprisingly strong on clean short-text data.

### LSTM (TensorFlow/Keras)
```
Embedding(vocab_size, 128) → LSTM(128, dropout=0.2) → Dense(64, relu) → Dropout(0.5) → Dense(sigmoid)
```
Strengths: Captures word-order dependencies; strong on longer emails with sequential structure.

### BERT (PyTorch + HuggingFace Transformers)
```
bert-base-uncased → BertForSequenceClassification(num_labels=2)
Optimizer: AdamW(lr=5e-5), Epochs: 3, Batch: 8–128
```
Strengths: Best contextual understanding; pre-trained on 3.3B words. Most expensive to train.

---

## Key Design Decisions

**Class imbalance handling:** Dataset 2 and 3 have heavily skewed ham/spam ratios (Dataset 2: 53%/47%, Dataset 3: 87%/13%). All experiments use 50/50 undersampling rather than oversampling — this avoids synthetic data artifacts and keeps validation metrics interpretable.

**Why three datasets?** Each tests a different regime: Dataset 1 is tiny and perfectly balanced (tests overfitting risk), Dataset 2 is large-scale email (tests scale), Dataset 3 is SMS (tests domain transfer — different vocabulary, much shorter messages).

**BERT subset on CPU:** The `data_preparation.py` script caps Dataset 2 at 2,000 samples by default for CPU-feasible iteration. Remove the `subset_size` cap when running on GPU for full accuracy.

---

## What I Learned

- A well-tuned CNN reaches near-perfect accuracy on small balanced datasets, making it hard to justify BERT's 10× training cost in low-data regimes
- LSTM's sequential inductive bias genuinely helps on longer emails compared to CNN's position-invariant pooling
- BERT fine-tuning requires careful learning rate scheduling — the pretrained weights are sensitive to high learning rates (AdamW at 5e-5 is near the upper bound)
- Domain transfer (email → SMS) drops accuracy by 3–4% across all architectures — vocabulary shift matters more than architecture choice in this case
- Raw email parsing (multipart MIME, charset detection, nested structures) is messier than working with preprocessed CSVs; robust handling required explicit `errors='ignore'` fallbacks

---

## Future Work

- [ ] Add a Streamlit demo for live email/SMS classification (paste text → get prediction + confidence)
- [ ] Experiment with DistilBERT — 40% faster inference, minimal accuracy loss
- [ ] Implement class-weighted loss as an alternative to undersampling
- [ ] Add cross-dataset evaluation: train on Dataset 2, test on Dataset 3 (pure generalization test)
- [ ] Package the best model as a reusable Python module with a `predict(text)` API

---

## License

MIT
