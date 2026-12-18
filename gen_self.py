import argparse, json, os
from vllm import LLM, SamplingParams
from gsm8k import load, get_answer

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
parser.add_argument("--out", default="cache/self_data.json")
args = parser.parse_args()

train = load("train")
llm = LLM(model=args.model, tokenizer="Qwen/Qwen2.5-0.5B-Instruct", dtype="half", gpu_memory_utilization=0.8)
outputs = llm.chat(train["prompt"], SamplingParams(n=4, temperature=1.0, max_tokens=512, seed=0))

data = []
for ex, out in zip(train, outputs):
  for o in out.outputs:
    if o.finish_reason == "stop" and get_answer(o.text) == ex["gold"]:
      data.append({"prompt": ex["prompt"], "completion": [{"role": "assistant", "content": o.text}]})
      break

os.makedirs("cache", exist_ok=True)
json.dump(data, open(args.out, "w"))
print(f"kept {len(data)} of {len(train)} questions ({len(data) / len(train):.0%})")
