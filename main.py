"""
Email Spam Classifier — BERT Fine-Tuning Pipeline
==================================================
Entry point for the full BERT training pipeline across three datasets.

Runs data_preparation.py which:
  1. Preprocesses and tokenizes each dataset
  2. Fine-tunes bert-base-uncased for 3 epochs per dataset
  3. Prints per-epoch loss, validation accuracy, and a full classification
     report (precision / recall / F1 for Ham and Spam)
  4. Saves the trained model + tokenizer to saved_model_dataset{0,1,3}/

For CNN and LSTM experiments, open the notebooks in CNN/ and LSTM/.

Usage
-----
    python main.py

Requirements
------------
    pip install -r requirements.txt

    Datasets must be placed at:
        dataset/dataset1/spam_Emails_data.csv
        dataset/dataset2/spam.csv
        dataset/dataset3/spam_dataset.csv

    Optional (raw email corpus for Dataset 0):
        ham_zipped/main_ham/
        spam_zipped/main_spam/
"""

import runpy
import os
import sys

if __name__ == "__main__":
    script = os.path.join(os.path.dirname(__file__), "data_preparation.py")
    print("=" * 60)
    print("Email Spam Classifier — BERT Pipeline")
    print("=" * 60)
    print(f"Running: {script}\n")

    # Verify datasets exist before kicking off a long training run
    required = [
        "./dataset/dataset1/spam_Emails_data.csv",
        "./dataset/dataset2/spam.csv",
        "./dataset/dataset3/spam_dataset.csv",
    ]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        print("ERROR: Missing dataset files. Download from Kaggle (see README) and place at:")
        for p in missing:
            print(f"  {p}")
        sys.exit(1)

    runpy.run_path(script, run_name="__main__")
