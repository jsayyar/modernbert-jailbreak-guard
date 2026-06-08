import json
import yaml
from pathlib import Path
import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments, set_seed

def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def normalize_label(value):
    if isinstance(value, str):
        value = value.strip().lower()
        if value == "benign": return 0
        if value == "jailbreak": return 1
        raise ValueError(f"Unknown label: {value}")
    if isinstance(value, (int, np.integer)): return int(value)
    raise ValueError(f"Unsupported storage type: {type(value)}")

def compute_security_metrics(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    false_negative_rate = float(fn / (fn + tp)) if (fn + tp) else 0.0
    false_positive_rate = float(fp / (fp + tn)) if (fp + tn) else 0.0
    
    return {
        "accuracy": float(accuracy),
        "precision_jailbreak": float(precision),
        "recall_jailbreak": float(recall),
        "f1_jailbreak": float(f1),
        "macro_f1": float(macro_f1),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "false_negative_rate": false_negative_rate,
        "false_positive_rate": false_positive_rate,
        "confusion_matrix": cm.tolist()
    }

def main():
    # 1. Load Configurations and Set Seed
    cfg = load_config()
    set_seed(cfg["training"]["seed"])

    # 2. Fetch Datasets and Tokenizer
    print("Fetching training distribution datasets...")
    dataset = load_dataset(cfg["dataset"]["name"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["base_model"])

    # 3. Dataset Preprocessing Map Execution
    def preprocess(batch):
        tokenized_inputs = tokenizer(
            batch[cfg["dataset"]["text_column"]],
            truncation=True,
            max_length=cfg["training"]["max_length"]
        )
        tokenized_inputs["labels"] = [normalize_label(x) for x in batch[cfg["dataset"]["label_column"]]]
        return tokenized_inputs
        
    tokenized = dataset.map(
        preprocess,
        batched=True,
        remove_columns=dataset[cfg["dataset"]["train_split"]].column_names
    )

    print("\nDataset preprocessing complete. Verified keys present in your tensors:")
    print(tokenized[cfg["dataset"]["train_split"]][0].keys())

    # 4. Initialize Sequence Classification Model Backbone
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model"]["base_model"],
        num_labels=2,
        id2label={0: "benign", 1: "jailbreak"},
        label2id={"benign": 0, "jailbreak": 1}
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        metrics = compute_security_metrics(labels, np.argmax(logits, axis=-1))
        return {k: v for k, v in metrics.items() if "matrix" not in k}

    # 5. Define Training Run Arguments
    args = TrainingArguments(
        output_dir=cfg["model"]["output_dir"],
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=float(cfg["training"]["learning_rate"]),
        per_device_train_batch_size=cfg["training"]["train_batch_size"],
        per_device_eval_batch_size=cfg["training"]["eval_batch_size"],
        num_train_epochs=cfg["training"]["num_train_epochs"],
        weight_decay=cfg["training"]["weight_decay"],
        load_best_model_at_end=True,
        metric_for_best_model="recall_jailbreak",
        greater_is_better=True,
        logging_steps=10,
        save_total_limit=1,
        report_to="none",
        use_cpu=False,
        bf16=True,
        optim="adamw_torch_fused",
        push_to_hub=True,
        hub_model_id=cfg["model"]["hub_model_id"],
        hub_strategy="end"
    )

    # 6. Instantiate Training Core Hook
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized[cfg["dataset"]["train_split"]],
        eval_dataset=tokenized[cfg["dataset"]["test_split"]],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics
    )
    print("Trainer initialization successful. Hardware optimization paths prepared.")

    # 7. Execute ModernBERT Training Pipeline Loop
    print("Initiating ModernBERT Fine-Tuning Execution Cycle on T4 GPU...")
    trainer.train()

    # 8. Test Set Predictions and Calculations
    print("Executing performance check against test splits...")
    predictions = trainer.predict(tokenized[cfg["dataset"]["test_split"]])
    
    final_metrics = compute_security_metrics(
        predictions.label_ids, 
        np.argmax(predictions.predictions, axis=-1)
    )
    print("Test predictions complete and metrics calculated.")

    # 9. Local Artifact Serialization
    Path("reports").mkdir(exist_ok=True)
    with open("reports/modernbert_metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)
        
    trainer.save_model(cfg["model"]["output_dir"])
    tokenizer.save_pretrained(cfg["model"]["output_dir"])
    print(f"Model artifacts and performance reports saved locally inside: {cfg['model']['output_dir']}")

    # 10. Push Target Parameters up to Hugging Face Profile
    print(f"Pushing optimized architecture weights and tokenizer mapping files to the Hub under: {cfg['model']['hub_model_id']}")
    trainer.push_to_hub(commit_message="Fine-Tuned ModernBERT Deployment Complete")
    print("\nPipeline Complete. Your model is live on the Hugging Face Hub!")

if __name__ == "__main__":
    main()