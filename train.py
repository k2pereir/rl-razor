import argparse, json, random
import torch
from datasets import Dataset, load_dataset, concatenate_datasets
from trl import SFTTrainer, SFTConfig, GRPOTrainer, GRPOConfig
from gsm8k import load, reward
from transformers import AutoModelForCausalLM

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)

parser = argparse.ArgumentParser()
parser.add_argument("--method", choices=["sft", "grpo"], required=True)
parser.add_argument("--lr", type=float, required=True)
parser.add_argument("--max_steps", type=int, default=-1)
parser.add_argument("--save_steps", type=int, default=50)
parser.add_argument("--self_data", action="store_true")
parser.add_argument("--distill_data", action="store_true")
parser.add_argument("--noise", type=float, default=0.0)
parser.add_argument("--mix", type=float, default=0.0)
args = parser.parse_args()

name = args.method
if args.self_data:
  name += "self"
if args.distill_data:
  name += "distill"
if args.noise:
  name += f"noise{int(args.noise * 100)}"
if args.mix:
  name += f"mix{args.mix:g}"
out = f"checkpoints/{name}_lr{args.lr}"
rng = random.Random(0)

if args.method == "sft":
  if args.self_data:
    data = Dataset.from_list(json.load(open("cache/self_data.json")))
  elif args.distill_data:
    data = Dataset.from_list(json.load(open("cache/distill_data.json")))
  else:
    data = load("train")
    if args.noise:
      bad = set(rng.sample(range(len(data)), int(args.noise * len(data))))
      def corrupt(ex, i):
        if i in bad:
          body = ex["completion"][0]["content"].rsplit("####", 1)[0]
          wrong = int(ex["gold"]) + rng.choice([-3, -2, -1, 1, 2, 3])
          ex["completion"] = [{"role": "assistant", "content": f"{body}#### {wrong}"}]
        return ex
      data = data.map(corrupt, with_indices=True)
    data = data.remove_columns("gold")

  if args.mix:
    alpaca = load_dataset("yahma/alpaca-cleaned", split="train").shuffle(seed=0)
    alpaca = alpaca.select(range(int(args.mix * len(data))))
    alpaca = alpaca.map(lambda ex: {
      "prompt": [{"role": "user", "content": ex["instruction"] + ("\n\n" + ex["input"] if ex["input"] else "")}],
      "completion": [{"role": "assistant", "content": ex["output"]}],
    }, remove_columns=alpaca.column_names)
    data = concatenate_datasets([data, alpaca]).shuffle(seed=0)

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
    save_steps=args.save_steps,
    save_only_model=True,
    logging_steps=10,
    report_to="none",
  )
  trainer = SFTTrainer(model=model, args=config, train_dataset=data)

elif args.method == "grpo":
  data = load("train").remove_columns("completion") # GRPO shouldn't be seeing the solutions

  def noisy_reward(completions, gold, **kwargs):
    return [1.0 - s if rng.random() < args.noise else s for s in reward(completions, gold)]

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
    reward_weights=[1.0, 0.0],
    lr_scheduler_type="constant_with_warmup",
    warmup_steps=50,
    save_steps=args.save_steps,
    save_only_model=True,
    bf16=False,
    logging_steps=10,
    report_to="none",
  )
  trainer = GRPOTrainer(model=model, reward_funcs=[noisy_reward, reward], args=config, train_dataset=data)

trainer.train()
