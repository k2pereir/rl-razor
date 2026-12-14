import argparse, json, os
from vllm import LLM, SamplingParams
from gsm8k import load, get_answer

BASE = "Qwen/Qwen2.5-0.5B-Instruct"

parser = argparse.ArgumentParser()
parser.add_argument("--model", default=BASE)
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
json.dump(results, open(out_file, "w"), indent=2)
