import argparse
import torch
from trl import SFTTrainer, SFTConfig
from gsm8k import load
from transformers import AutoModelForCausalLM

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)

parser = argparse.ArgumentParser()
parser.add_argument("--method", choices=["sft", "grpo"], required=True)
parser.add_argument("--lr", type=float, required=True)
parser.add_argument("--max_steps", type=int, default=-1)
args = parser.parse_args()
out = f"checkpoints/{args.method}_lr{args.lr}"

if args.method == "sft":
  data = load("train").remove_columns("gold") # we don't need gold for SFT
  config = SFTConfig(
    # hyperparameters from the paper
    output_dir=out,
    learning_rate=args.lr,
    num_train_epochs=1,
    max_steps=args.max_steps,
    per_device_train_batch_size=16,
    lr_scheduler_type="constant_with_warmup",
    warmup_steps=50,
    bf16=False,
    save_steps=50,
    save_only_model=True,
    logging_steps=10,
    report_to="none",
  )
  trainer = SFTTrainer(model=model, args=config, train_dataset=data)

trainer.train()
  
