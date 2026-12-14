import argparse, json, os
import torch
import lm_eval
from vllm import LLM, SamplingParams
from gsm8k import load, get_answer
from transformers import AutoModelForCausalLM

BASE = "Qwen/Qwen2.5-0.5B-Instruct"

parser = argparse.ArgumentParser()
parser.add_argument("--model", default=BASE)
parser.add_argument("--limit", type=int, default=250)
args = parser.parse_args()

if args.model == BASE:
  out_file = "results/base.json"
else:
  out_file = args.model.replace("checkpoints", "results").rstrip("/") + ".json"
os.makedirs(os.path.dirname(out_file), exist_ok=True)
results = {"model": args.model}

# GSM8K accuracy
test = load("test")
llm = LLM(model=args.model, tokenizer=BASE, dtype="half", gpu_memory_utilization=0.5)
outputs = llm.chat(test["prompt"], SamplingParams(temperature=0, max_tokens=512))
correct = 0
for out, gold in zip(outputs, test["gold"]):
  if get_answer(out.outputs[0].text) == gold:
    correct += 1
results["gsm8k_acc"] = correct / len(test)
print("GSM8K accuracy:", results["gsm8k_acc"])

# compute KL
SAMPLES = "cache/base_samples.json"
if args.model == BASE:
  # get the base model to write one answer per question
  samples = llm.chat(test["prompt"], SamplingParams(temperature=1.0, max_tokens=512, seed=0))
  samples = [{"prompt_ids": s.prompt_token_ids, "answer_ids": list(s.outputs[0].token_ids)} for s in samples]
  os.makedirs("cache", exist_ok=True)
  json.dump(samples, open(SAMPLES, "w"))
  results["kl"] = 0.0 # if we're looking at base vs itself it must be 0 by definition
else:
  samples = json.load(open(SAMPLES))
  def answer_logprob(model, prompt_ids, answer_ids):
    # how likely is the model to write answer_ids after prompt_ids
    ids = torch.tensor([prompt_ids + answer_ids], device="cuda")
    with torch.no_grad():
      logits = model(ids).logits[0, len(prompt_ids) - 1 : -1]
    logprobs = torch.log_softmax(logits, dim=-1)
    return logprobs[torch.arange(len(answer_ids)), torch.tensor(answer_ids, device="cuda")].sum().item()
  base_model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32).cuda()
  this_model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).cuda()
  total = 0

  for s in samples:
    total += answer_logprob(base_model, s["prompt_ids"], s["answer_ids"]) - answer_logprob(this_model, s["prompt_ids"], s["answer_ids"])
  results["kl"] = total / len(samples)
  del base_model, this_model
  torch.cuda.empty_cache()

print("KL:", results["kl"])

# forgetting benchmarks from the paper
os.environ["HF_ALLOW_CODE_EVAL"] = "1"
METRICS = {
  "hellaswag": "acc_norm,none",
  "truthfulqa_mc2": "acc,none",
  "mmlu": "acc,none",
  "winogrande": "acc,none",
  "ifeval": "prompt_level_strict_acc,none",
  "humaneval_instruct": "pass@1,create_test",
}
bench = lm_eval.simple_evaluate(
  model="hf",
  model_args=f"pretrained={args.model},tokenizer={BASE},dtype=float32",
  tasks=list(METRICS),
  limit=args.limit,
  batch_size=4,
  apply_chat_template=True,
  confirm_run_unsafe_code=True,
)
scores = {}
for task, metric in METRICS.items():
  r = bench["results"].get(task, {})
  if metric in r:
    scores[task] = r[metric]
  else:
    print(f"!! {task}: couldn't find '{metric}'. Available: {list(r)}")
results["benchmarks"] = scores
results["bench_avg"] = sum(scores.values()) / len(scores)
print("Benchmarks:", scores, "avg:", results["bench_avg"])

json.dump(results, open(out_file, "w"), indent=2)
