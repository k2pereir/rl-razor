import argparse
import torch
from trl import SFTTrainer, SFTConfig, GRPOTrainer, GRPOConfig
from gsm8k import load, reward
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
elif args.method == "grpo":
  data = load("train").remove_columns("completion") # GRPO shouldn't be seeing the solutions
  config = GRPOConfig(
    output_dir=out,
    learning_rate=args.lr,
    num_train_epochs=1,
    max_steps=args.max_steps,
    num_generations=8, # paper used 64 but that's too big
    per_device_train_batch_size=8,
    gradient_accumulation_steps=8,
    max_completion_length=512, # answer cap
    beta=0.0, # paper turned off KL penalty
    loss_type="dr_grpo",
    scale_rewards=False,
    lr_scheduler_type="constant_with_warmup",
    warmup_steps=50,
    save_steps=50,
    save_only_model=True,
    bf16=False,
    logging_steps=10,
    report_to="none",
  )
  trainer = GRPOTrainer(model=model, reward_funcs=reward, args=config, train_dataset=data)

trainer.train()
  
