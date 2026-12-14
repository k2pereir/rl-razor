import re
from datasets import load_dataset

INSTRUCTION = (
  "Solve the math problem step by step. Put the final answer on the end like #### <number>"
)

def get_answer(text):
  # find the final number in a response, either take what comes after #### or take the last number
  text = text.replace(",", "").replace("$", "")
  if "####" in text:
    nums = re.findall(r"-?\d+\.?\d*", text.split("####")[-1])
    if nums:
      return float(nums[0])
  nums = re.findall(r"-?\d+\.?\d*", text)
  if nums:
    return float(nums[-1])
  else:
    return None

def load(split):
  ds = load_dataset("openai/gsm8k", "main", split=split)
  return ds.map(lambda ex: {
    "prompt": [{"role": "user", "content": ex["question"] + "\n\n" + INSTRUCTION}],
    "completion": [{"role": "assistant", "content": re.sub(r"<<.*?>>", "", ex["answer"])}],
    "gold": get_answer(ex["answer"]),
  }, remove_columns = ds.column_names)

def reward(completions, gold, **kwargs):
  scores = []
  for c, g in zip(completions, gold):
    if get_answer(c[0]["content"]) == g:
      scores.append(1.0)
    else:
      scores.append(0.0)
  return scores
