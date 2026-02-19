"""
Fine-tune xlm-roberta-base for Arabic AI text detection.
Multi-generator training data (ALLaM, Jais, Llama, GPT-4).
NO Arabic normalization — preserves detection signals.
"""

import os
import random
import numpy as np
import torch
from datasets import load_dataset, Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report

# ── Config ──────────────────────────────────────────────────────────────
MODEL_NAME = "xlm-roberta-base"
OUTPUT_DIR = "./Models/xlmr_detector"
MAX_LENGTH = 256
BATCH_SIZE = 32
LEARNING_RATE = 3e-5
EPOCHS = 3
SEED = 42
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01

# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# ── 1. Build Dataset ───────────────────────────────────────────────────
def build_dataset():
    """Flatten KFUPM datasets into (text, label) pairs."""
    texts = []
    labels = []  # 0 = human, 1 = AI

    # Abstracts: 3 splits × (1 human + 4 AI generators)
    print("Loading abstracts dataset...")
    abstracts = load_dataset("KFUPM-JRCAI/arabic-generated-abstracts")

    ai_cols_abstracts = [
        "allam_generated_abstract",
        "jais_generated_abstract",
        "llama_generated_abstract",
        "openai_generated_abstract",
    ]

    for split_name in abstracts:
        ds = abstracts[split_name]
        for row in ds:
            # Human text
            human_text = row["original_abstract"]
            if human_text and len(human_text.strip()) > 30:
                texts.append(human_text.strip())
                labels.append(0)

            # AI texts (all 4 generators)
            for col in ai_cols_abstracts:
                ai_text = row.get(col)
                if ai_text and len(ai_text.strip()) > 30:
                    texts.append(ai_text.strip())
                    labels.append(1)

    # Social media posts
    print("Loading social media dataset...")
    social = load_dataset("KFUPM-JRCAI/arabic-generated-social-media-posts")

    ai_cols_social = [
        "allam_generated_post",
        "jais_generated_post",
        "llama_generated_post",
        "openai_generated_post",
    ]

    for split_name in social:
        ds = social[split_name]
        for row in ds:
            human_text = row["original_post"]
            if human_text and len(human_text.strip()) > 30:
                texts.append(human_text.strip())
                labels.append(0)

            for col in ai_cols_social:
                ai_text = row.get(col)
                if ai_text and len(ai_text.strip()) > 30:
                    texts.append(ai_text.strip())
                    labels.append(1)

    # Also load existing training data if available
    csv_path = "Hybrid_model_code/features_gemini_vs_human_augmented.csv"
    if os.path.exists(csv_path):
        print("Loading existing Gemini dataset...")
        import pandas as pd
        df = pd.read_csv(csv_path)
        # The CSV has features, not raw text — skip it
        # We'd need the raw text file instead

    print(f"\nDataset built:")
    print(f"  Total samples: {len(texts)}")
    print(f"  Human (0): {labels.count(0)}")
    print(f"  AI (1): {labels.count(1)}")
    print(f"  AI ratio: {labels.count(1)/len(labels)*100:.1f}%")

    return texts, labels


def create_splits(texts, labels, test_ratio=0.1, val_ratio=0.1):
    """Stratified train/val/test split with balanced training set."""
    # Combine and shuffle
    combined = list(zip(texts, labels))
    random.shuffle(combined)

    # Separate by class for stratification
    human = [(t, l) for t, l in combined if l == 0]
    ai = [(t, l) for t, l in combined if l == 1]

    def split_list(data, test_r, val_r):
        n = len(data)
        test_n = int(n * test_r)
        val_n = int(n * val_r)
        return data[test_n + val_n:], data[test_n:test_n + val_n], data[:test_n]

    human_train, human_val, human_test = split_list(human, test_ratio, val_ratio)
    ai_train, ai_val, ai_test = split_list(ai, test_ratio, val_ratio)

    # Balance training set: downsample AI to 2x human count
    # This keeps diversity while reducing imbalance
    max_ai = len(human_train) * 2
    if len(ai_train) > max_ai:
        random.shuffle(ai_train)
        ai_train = ai_train[:max_ai]
        print(f"  Balanced training: {len(human_train)} human + {len(ai_train)} AI")

    train = human_train + ai_train
    val = human_val + ai_val
    test = human_test + ai_test

    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)

    def to_dataset(pairs):
        t, l = zip(*pairs) if pairs else ([], [])
        return Dataset.from_dict({"text": list(t), "label": list(l)})

    return DatasetDict({
        "train": to_dataset(train),
        "validation": to_dataset(val),
        "test": to_dataset(test),
    })


# ── 2. Tokenize ───────────────────────────────────────────────────────
print(f"Loading tokenizer: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_fn(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )


# ── 3. Metrics ─────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted"),
        "precision": precision_score(labels, preds, average="weighted"),
        "recall": recall_score(labels, preds, average="weighted"),
    }


# ── 4. Main ───────────────────────────────────────────────────────────
def main():
    # Build and split
    texts, labels = build_dataset()
    dataset = create_splits(texts, labels)

    print(f"\nSplits:")
    for k, v in dataset.items():
        print(f"  {k}: {len(v)} samples")

    # Tokenize
    print("\nTokenizing...")
    tokenized = dataset.map(tokenize_fn, batched=True, batch_size=256, remove_columns=["text"])
    tokenized.set_format("torch")

    # Model
    print(f"\nLoading model: {MODEL_NAME}")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label={0: "human", 1: "ai"},
        label2id={"human": 0, "ai": 1},
    )

    # Training args
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        gradient_accumulation_steps=1,
        num_train_epochs=EPOCHS,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=50,
        save_total_limit=2,
        seed=SEED,
        fp16=False,  # MPS doesn't support fp16
        dataloader_num_workers=0,  # MPS compatibility
        report_to="none",
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    # Train
    print("\n" + "=" * 60)
    print("TRAINING STARTED")
    print("=" * 60)
    trainer.train()

    # Evaluate on test set
    print("\n" + "=" * 60)
    print("TEST EVALUATION")
    print("=" * 60)
    test_results = trainer.evaluate(tokenized["test"])
    print(f"\nTest Results:")
    for k, v in test_results.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    # Detailed classification report
    test_preds = trainer.predict(tokenized["test"])
    preds = np.argmax(test_preds.predictions, axis=-1)
    print(f"\n{classification_report(tokenized['test']['label'], preds, target_names=['Human', 'AI'])}")

    # Save best model
    best_path = os.path.join(OUTPUT_DIR, "best")
    trainer.save_model(best_path)
    tokenizer.save_pretrained(best_path)
    print(f"\nBest model saved to: {best_path}")

    return test_results


if __name__ == "__main__":
    main()
