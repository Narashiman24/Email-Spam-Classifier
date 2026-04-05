# %%
import os
import re
import pandas as pd
from collections import Counter
from bs4 import BeautifulSoup
from urllib.parse import urlparse

import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

from email import policy
from email.parser import BytesParser

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer, BertForSequenceClassification, AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# %%

ham_dir = "./ham_zipped/main_ham"
spam_dir = "./spam_zipped/main_spam"

ham_fnames = sorted(os.listdir(ham_dir))
spam_fnames = sorted(os.listdir(spam_dir))

ham_fnames

# %%
def extract_email_body(fname, is_spam=False):
    directory = spam_dir if is_spam else ham_dir
    path = os.path.join(directory, fname)
    with open(path, "rb") as f:
        msg = BytesParser(policy=policy.default).parse(f)
        def decode_payload(part):
            charset = part.get_content_charset() or 'utf-8'
            try:
                return part.get_payload(decode=True).decode(charset, errors='ignore')
            except:
                return ''
        if msg.is_multipart():
            parts = [decode_payload(part) for part in msg.walk() if part.get_content_type() == 'text/plain']
            return "\n".join(parts).strip()
        else:
            return decode_payload(msg).strip()

def get_structure(email_obj):
    payload = email_obj.get_payload()
    if isinstance(payload, list):
        return "multipart({})".format(", ".join(get_structure(sub) for sub in payload))
    else:
        return email_obj.get_content_type()

def email_structure_counter(fnames, is_spam=False):
    directory = spam_dir if is_spam else ham_dir
    structs = Counter()
    for fname in fnames:
        path = os.path.join(directory, fname)
        with open(path, "rb") as f:
            msg = BytesParser(policy=policy.default).parse(f)
            structs[get_structure(msg)] += 1
    return structs

def draw_wordcloud(struct_freq, title):
    wordcloud = WordCloud(width=1600, height=800, random_state=2201)
    wordcloud.generate_from_frequencies(frequencies=struct_freq)
    plt.figure(figsize=(20, 10))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.title(title)
    plt.tight_layout(pad=0)
    plt.show()

def get_top_words(texts, n=20):
    all_words = Counter()
    for text in texts:
        text = re.sub(r"[.,!?:;]", "", text.lower())
        all_words.update(text.split())
    return all_words.most_common(n)

# %%

ham_data = [{'content': extract_email_body(fname, is_spam=False), 'label': 0} for fname in ham_fnames]
spam_data = [{'content': extract_email_body(fname, is_spam=True), 'label': 1} for fname in spam_fnames]
df = pd.DataFrame(ham_data + spam_data)
df

# %%

ham_texts = df[df['label'] == 0]['content']
spam_texts = df[df['label'] == 1]['content']
ham_texts

# %%
ham_lengths = [len(text.split()) for text in ham_texts]
spam_lengths = [len(text.split()) for text in spam_texts]
ham_lengths

# %%

plt.figure(figsize=(10, 6))
sns.histplot(ham_lengths, color='blue', label='Ham', kde=True, stat='density', bins=30, alpha=0.6)
sns.histplot(spam_lengths, color='red', label='Spam', kde=True, stat='density', bins=30, alpha=0.6)
plt.xlabel("Number of Words per Email")
plt.ylabel("Density")
plt.title("Email Length Distribution")
plt.legend()
plt.show()

# %%
top_ham_words = get_top_words(ham_texts)
top_spam_words = get_top_words(spam_texts)

top_ham_df = pd.DataFrame(top_ham_words, columns=['word', 'count'])
top_spam_df = pd.DataFrame(top_spam_words, columns=['word', 'count'])

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
sns.barplot(data=top_ham_df, x='count', y='word', palette='Blues_d')
plt.title("Top 20 Frequent Words in Ham Emails")
plt.xlabel("Frequency")
plt.ylabel("Word")

plt.subplot(1, 2, 2)
sns.barplot(data=top_spam_df, x='count', y='word', palette='Reds_d')
plt.title("Top 20 Frequent Words in Spam Emails")
plt.xlabel("Frequency")
plt.ylabel("")
plt.tight_layout()
plt.show()

# %%
ham_structs = email_structure_counter(ham_fnames, is_spam=False)
draw_wordcloud(ham_structs, title="Ham Email Structures")


# %%
spam_structs = email_structure_counter(spam_fnames, is_spam=True)
draw_wordcloud(spam_structs, title="Spam Email Structures")

# %%
class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, item):
        encoding = self.tokenizer.encode_plus(
            self.texts[item],
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(self.labels[item], dtype=torch.long)
        }

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
MAX_LEN = 64

train_texts, val_texts, train_labels, val_labels = train_test_split(
    df['content'].values, df['label'].values, test_size=0.2, random_state=42
)

train_dataset = TextDataset(train_texts, train_labels, tokenizer, MAX_LEN)
val_dataset = TextDataset(val_texts, val_labels, tokenizer, MAX_LEN)
train_dataloader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=8)

train_dataloader

# %%

model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
optimizer = AdamW(model.parameters(), lr=5e-5)

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
model.to(device)


model

# %%
# Train BERT on the raw email corpus (Dataset 0).
# 3 epochs is the minimum for meaningful fine-tuning of bert-base-uncased.
EPOCHS = 3
for epoch in range(EPOCHS):
    model.train()
    total_train_loss = 0
    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    for step, batch in enumerate(train_dataloader):
        batch = {key: value.to(device) for key, value in batch.items()}
        optimizer.zero_grad()
        outputs = model(**batch)
        loss = outputs.loss
        total_train_loss += loss.item()
        loss.backward()
        optimizer.step()
        if step % 10 == 0:
            print(f"  Batch {step}/{len(train_dataloader)} - Loss: {loss.item():.4f}")
    avg_train_loss = total_train_loss / len(train_dataloader)
    print(f"Epoch {epoch + 1} Training Loss: {avg_train_loss:.4f}")
    model.eval()
    predictions, true_labels = [], []
    for batch in val_dataloader:
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.no_grad():
            outputs = model(**batch)
        logits = outputs.logits
        preds = torch.argmax(logits, dim=-1)
        predictions.extend(preds.cpu().numpy())
        true_labels.extend(batch['labels'].cpu().numpy())
    accuracy = accuracy_score(true_labels, predictions)
    print(f"Validation Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(true_labels, predictions, target_names=["Ham", "Spam"]))

# Save the fine-tuned model so it can be loaded for inference without retraining.
model.save_pretrained('./saved_model_dataset0/')
tokenizer.save_pretrained('./saved_model_dataset0/')
print("Model saved to ./saved_model_dataset0/")

# %%
## Dataset1  https://www.kaggle.com/datasets/meruvulikith/190k-spam-ham-email-dataset-for-classification

# %%
dataset_one_path = './dataset/dataset1/spam_Emails_data.csv'
df_new = pd.read_csv(dataset_one_path)
print(df_new)
df_new['label'] = df_new['label'].map({'Ham': 0, 'Spam': 1})
df_new = df_new.dropna()

# %%
df_new

# %%
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df_new['text'].values, df_new['label'].values, test_size=0.2, random_state=42
)

# %%
subset_size = 2000
train_texts = train_texts[:subset_size]
train_labels = train_labels[:subset_size]
val_texts = val_texts[:subset_size]
val_labels = val_labels[:subset_size]


train_dataset = TextDataset(train_texts, train_labels, tokenizer, MAX_LEN)
val_dataset = TextDataset(val_texts, val_labels, tokenizer, MAX_LEN)
train_dataloader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=8)

# %%
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
optimizer = AdamW(model.parameters(), lr=5e-5)

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
model.to(device)

# %%
# 3 epochs is the minimum for meaningful BERT fine-tuning.
EPOCHS = 3
for epoch in range(EPOCHS):
    model.train()
    total_train_loss = 0
    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    for step, batch in enumerate(train_dataloader):
        batch = {key: value.to(device) for key, value in batch.items()}
        optimizer.zero_grad()
        outputs = model(**batch)
        loss = outputs.loss
        total_train_loss += loss.item()
        loss.backward()
        optimizer.step()
        if step % 10 == 0:
            print(f"  Batch {step}/{len(train_dataloader)} - Loss: {loss.item():.4f}")
    avg_train_loss = total_train_loss / len(train_dataloader)
    print(f"Epoch {epoch + 1} Training Loss: {avg_train_loss:.4f}")
    model.eval()
    predictions, true_labels = [], []
    for batch in val_dataloader:
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.no_grad():
            outputs = model(**batch)
        logits = outputs.logits
        preds = torch.argmax(logits, dim=-1)
        predictions.extend(preds.cpu().numpy())
        true_labels.extend(batch['labels'].cpu().numpy())
    accuracy = accuracy_score(true_labels, predictions)
    print(f"Validation Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(true_labels, predictions, target_names=["Ham", "Spam"]))

model.save_pretrained('./saved_model_dataset1_190k/')
tokenizer.save_pretrained('./saved_model_dataset1_190k/')
print("Model saved to ./saved_model_dataset1_190k/")

# %%
## Dataset2  https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset/data

# %%
dataset_two_path = './dataset/dataset2/spam.csv'
df_two = pd.read_csv(dataset_two_path, usecols=['v1', 'v2'], encoding='latin1')
df_two = df_two.rename(columns={'v1': 'label', 'v2': 'text'})
df_two

# %%
df_two['label'] = df_two['label'].map({'ham': 0, 'spam': 1})
df_two = df_two.dropna()

# %%
df_two

# %%
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df_two['text'].values, df_two['label'].values, test_size=0.2, random_state=42
)

# %%
# Subset to 2000 samples for faster iteration on CPU.
# Remove or increase this cap when training on GPU for full accuracy.
subset_size = 2000
train_texts = train_texts[:subset_size]
train_labels = train_labels[:subset_size]
val_texts = val_texts[:subset_size]
val_labels = val_labels[:subset_size]


train_dataset = TextDataset(train_texts, train_labels, tokenizer, MAX_LEN)
val_dataset = TextDataset(val_texts, val_labels, tokenizer, MAX_LEN)
train_dataloader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=8)

# %%
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
optimizer = AdamW(model.parameters(), lr=5e-5)

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
model.to(device)

# 3 epochs is the minimum for meaningful BERT fine-tuning.
EPOCHS = 3
for epoch in range(EPOCHS):
    model.train()
    total_train_loss = 0
    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    for step, batch in enumerate(train_dataloader):
        batch = {key: value.to(device) for key, value in batch.items()}
        optimizer.zero_grad()
        outputs = model(**batch)
        loss = outputs.loss
        total_train_loss += loss.item()
        loss.backward()
        optimizer.step()
        if step % 10 == 0:
            print(f"  Batch {step}/{len(train_dataloader)} - Loss: {loss.item():.4f}")
    avg_train_loss = total_train_loss / len(train_dataloader)
    print(f"Epoch {epoch + 1} Training Loss: {avg_train_loss:.4f}")
    model.eval()
    predictions, true_labels = [], []
    for batch in val_dataloader:
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.no_grad():
            outputs = model(**batch)
        logits = outputs.logits
        preds = torch.argmax(logits, dim=-1)
        predictions.extend(preds.cpu().numpy())
        true_labels.extend(batch['labels'].cpu().numpy())
    accuracy = accuracy_score(true_labels, predictions)
    print(f"Validation Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(true_labels, predictions, target_names=["Ham", "Spam"]))

model.save_pretrained('./saved_model_dataset1/')
tokenizer.save_pretrained('./saved_model_dataset1/')
print("Model saved to ./saved_model_dataset1/")

# %%
## Dataset3  https://www.kaggle.com/datasets/devildyno/email-spam-or-not-classification/data

# %%
dataset_three_path = './dataset/dataset3/spam_dataset.csv'
df_three = pd.read_csv(dataset_three_path)
df_three


# %%
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df_three['message_content'].values, df_three['is_spam'].values, test_size=0.2, random_state=42
)

# %%
train_dataset = TextDataset(train_texts, train_labels, tokenizer, MAX_LEN)
val_dataset = TextDataset(val_texts, val_labels, tokenizer, MAX_LEN)
train_dataloader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=8)

# %%
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
optimizer = AdamW(model.parameters(), lr=5e-5)

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
model.to(device)

# 3 epochs is the minimum for meaningful BERT fine-tuning.
EPOCHS = 3
for epoch in range(EPOCHS):
    model.train()
    total_train_loss = 0
    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    for step, batch in enumerate(train_dataloader):
        batch = {key: value.to(device) for key, value in batch.items()}
        optimizer.zero_grad()
        outputs = model(**batch)
        loss = outputs.loss
        total_train_loss += loss.item()
        loss.backward()
        optimizer.step()
        if step % 10 == 0:
            print(f"  Batch {step}/{len(train_dataloader)} - Loss: {loss.item():.4f}")
    avg_train_loss = total_train_loss / len(train_dataloader)
    print(f"Epoch {epoch + 1} Training Loss: {avg_train_loss:.4f}")
    model.eval()
    predictions, true_labels = [], []
    for batch in val_dataloader:
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.no_grad():
            outputs = model(**batch)
        logits = outputs.logits
        preds = torch.argmax(logits, dim=-1)
        predictions.extend(preds.cpu().numpy())
        true_labels.extend(batch['labels'].cpu().numpy())
    accuracy = accuracy_score(true_labels, predictions)
    print(f"Validation Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(true_labels, predictions, target_names=["Ham", "Spam"]))

model.save_pretrained('./saved_model_dataset3/')
tokenizer.save_pretrained('./saved_model_dataset3/')
print("Model saved to ./saved_model_dataset3/")


