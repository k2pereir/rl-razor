import sys
from vllm import LLM, SamplingParams
from gsm8k import load, get_answer

test = load("test").select(range(5))
llm = LLM(model=sys.argv[1], tokenizer="Qwen/Qwen2.5-0.5B-Instruct", dtype="float32", gpu_memory_utilization=0.5)
outs = llm.chat(test["prompt"], SamplingParams(temperature=0, max_tokens=512))
for o, gold in zip(outs, test["gold"]):
  text = o.outputs[0].text
  print("=" * 50)
  print(text)
  print(f"extracted: {get_answer(text)} | gold: {gold} | length: {len(o.outputs[0].token_ids)} tokens")
