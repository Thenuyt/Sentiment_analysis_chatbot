# model_training/train_model.py

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import torch

# 1. Load dataset (IMDb movie reviews)
dataset = load_dataset("imdb")

# 2. Load tokenizer
model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Tokenization function
def tokenize(batch):
    return tokenizer(batch['text'], padding="max_length", truncation=True, max_length=256)

dataset = dataset.map(tokenize, batched=True)

# 3. Set format for PyTorch
dataset = dataset.rename_column("label", "labels")
dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

train_dataset = dataset["train"].shuffle(seed=42).select(range(20000))  # use subset for speed
test_dataset = dataset["test"].shuffle(seed=42).select(range(5000))

# 4. Load pre-trained model
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

# 5. Training arguments
training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",         
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=2,
    weight_decay=0.01,
    logging_dir="./logs",
)


# 6. Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

# 7. Train
trainer.train()

# 8. Save fine-tuned model
save_path = "./sentiment_model"
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)

print(f"✅ Fine-tuned model saved at {save_path}")
