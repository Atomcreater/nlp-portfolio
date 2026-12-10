"""Compare TF-IDF and fine-tuned BERT-tiny on the same SST-2 split."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import BertForSequenceClassification, BertTokenizerFast

from data_split import prepare_training

SEED = 42
TRAIN_SIZE = 6000
EPOCHS = 4
LEARNING_RATE = 5e-5
MAX_LENGTH = 64
BATCH_SIZE = 32


def load_rows(path):
    data = pq.read_table(path, columns=["sentence", "label"]).to_pydict()
    return list(zip(data["sentence"], data["label"]))


def scores(labels, predictions):
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro"),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def tensor_dataset(rows, tokenizer):
    texts, labels = zip(*rows)
    inputs = tokenizer(list(texts), truncation=True, max_length=MAX_LENGTH,
                       padding="max_length", return_tensors="pt")
    return TensorDataset(inputs["input_ids"], inputs["attention_mask"], torch.tensor(labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device(args.device)

    train_path = args.data / "train.parquet"
    validation_path = args.data / "validation.parquet"
    heldout = load_rows(validation_path)
    training = prepare_training(load_rows(train_path), heldout, TRAIN_SIZE, SEED)
    train_text, train_labels = zip(*training)
    eval_text, eval_labels = zip(*heldout)
    print(f"device={device} train={len(training)} heldout={len(heldout)}", flush=True)

    baseline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2),
                             LogisticRegression(max_iter=1000, random_state=SEED))
    baseline.fit(train_text, train_labels)
    baseline_scores = scores(eval_labels, baseline.predict(eval_text))
    print("TF-IDF:", baseline_scores, flush=True)

    tokenizer = BertTokenizerFast.from_pretrained(args.checkpoint, local_files_only=True)
    model = BertForSequenceClassification.from_pretrained(
        args.checkpoint, num_labels=2, id2label={0: "NEGATIVE", 1: "POSITIVE"},
        label2id={"NEGATIVE": 0, "POSITIVE": 1}, local_files_only=True,
    ).to(device)
    train_loader = DataLoader(tensor_dataset(training, tokenizer), batch_size=BATCH_SIZE,
                              shuffle=True, generator=torch.Generator().manual_seed(SEED))
    eval_loader = DataLoader(tensor_dataset(heldout, tokenizer), batch_size=BATCH_SIZE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    losses = []
    for epoch in range(EPOCHS):
        started = time.monotonic()
        model.train()
        batch_losses = []
        for ids, mask, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            result = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device))
            result.loss.backward()
            optimizer.step()
            batch_losses.append(result.loss.detach())
        loss = torch.stack(batch_losses).mean().item()
        losses.append(loss)
        print(f"epoch={epoch + 1} loss={loss:.4f} seconds={time.monotonic() - started:.1f}", flush=True)

    model.eval()
    predictions = []
    with torch.inference_mode():
        for ids, mask, _ in eval_loader:
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
            predictions.extend(logits.argmax(dim=-1).tolist())
    bert_scores = scores(eval_labels, predictions)
    print("BERT-tiny:", bert_scores, flush=True)
    model.save_pretrained(args.output / "model", safe_serialization=True)
    tokenizer.save_pretrained(args.output / "model")

    results = {
        "dataset": "stanfordnlp/sst2",
        "checkpoint": "prajjwal1/bert-tiny@6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837",
        "data_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (train_path, validation_path)},
        "train_examples": len(training),
        "heldout_examples": len(heldout),
        "train_labels": dict(Counter(train_labels)),
        "heldout_labels": dict(Counter(eval_labels)),
        "seed": SEED,
        "device": args.device,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "train_loss": losses,
        "tfidf_logreg": baseline_scores,
        "bert_tiny": bert_scores,
    }
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
