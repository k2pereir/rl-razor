# rl-razor

Reproducing results from [RL's Razor: Why Online Reinforcement Learning Forgets Less](https://arxiv.org/abs/2509.04259) on a small scale to fine-tune Qwen2.5-0.5B-Instruct on GSM8K math problems with both SFT and GRPO

The paper's claim is that fine-tuning with reinforcement learning teaches a model a new task while forgetting less of what it already knew than supervised fine-tuning. It also says the amount of forgetting can be predicted by how far the model's outputs drift from the original model (KL divergence).

Here I fine-tuned Qwen2.5-0.5B-Instruct on GSM8K math problems with both SFT and GRPO. Forgetting was then measured on six unrelated benchmarks - HellaSwag, TruthfulQA, MMLU, Winogrande, IFEval and HumanEval

## File breakdown
gsm8k.py - loads GSM8K, builds prompts, extracts and grades answers
train.py - fine-tunes with either SFT or GRPO (plus options for the follow-up experiments: --self_data, --distill_data, --noise, --mix)
gen_self.py - has a model answer the GSM8K training questions and keeps the correct ones as SFT data
eval.py - measures GSM8K accuracy, KL from base model, and benchmark scores
plot.py - makes kl.png and tradeoff.png
peek.py - lets you peek at a few model results

## How to run
Everything ran on one RTX 6000 in fp32
```bash
python eval.py
python train.py --method sft --lr 3e-5           # or --method grpo --lr 1e-6
python eval.py --model checkpoints/sft_lr3e-05/checkpoint-400
python plot.py
```
Rough timing - SFT ~30 min a run, GRPO ~6.5 hours a run, eval ~40 min per checkpoint

## Results
![tradeoff](tradeoff.png)

| Run | GSM8K accuracy | Avg. benchmark score |
|---|---|---|
| Base model | 45.6% | 39.8 |
| GRPO, lr 1e-6 | 49.6 – 55.3% | 38.1 – 39.5 |
| GRPO, lr 3e-6 | 33.4 – 46.3% | 39.3 – 40.7 |
| GRPO, lr 1e-5 | collapsed | not evaluated |
| SFT, lr 1e-5 | 29.1 – 32.0% | 36.8 – 37.9 |
| SFT, lr 3e-5 | 15.2 – 22.7% | 33.1 – 35.5 |
| SFT, lr 1e-4 | 5.8 – 10.4% | 27.2 – 29.4 |

SO WHAT HAPPENED?!
- GRPO learned without forgetting - it looks like the most stable run raised GSM8K accuracy by about 10 points and its benchmark scores didn't stray too much, this matched the paper
- SFT forgot and forgot more at higher learning rates - benchmark scores dropped 2, 6 and 12 points
- SFT also got worse at GSM8K - It trained on GSM8K's human-written solutions which are short, the model learned to copy that style and its reasoning suffered because of that. Training on better solutions fixed this, see followups below
- GRPO was unstable at higher learning rates - At 1e-5 it collapsed right after warmup and at 3e-6 the reward stalled and drifted back down

![kl](kl.png)

Does KL predict forgetting?
- Mostly! Across the stable runs the fit is R² = 0.84
- The plot shows R² = 0.33 because it includes the GRPO 3e-6 run which changed how it writes math answers a lot but barely forgot
- The biggest exception is SFT on its own answers at lr 3e-5, which had low KL but still forgot ~6 points

## Follow up experiments
SFT runs at lr 3e-5 compared against regular SFT at 3e-5. SFT runs at lr 1e-5 compared against GRPO

| Run | GSM8K accuracy | Avg. benchmark score |
|---|---|---|
| Regular SFT, lr 3e-5 (for reference) | 22.7% | 33.1 |
| Regular GRPO, lr 1e-6 at 300 steps (for reference) | 54.1% | 39.4 |
| SFT on its own correct answers, lr 3e-5 | 28.8% | 33.6 |
| SFT on its own correct answers, lr 1e-5 | 43.0% | 38.4 |
| SFT with 30% wrong final answers, lr 3e-5 | 21.6% | 33.2 |
| GRPO with 30% flipped rewards, lr 1e-6 (300 steps) | 43.5% | 38.5 |
| SFT + general data 1:1, lr 3e-5 | 23.4% | 32.9 |
| SFT + general data 3:1, lr 3e-5 | 20.5% | 34.4 |
| SFT on GRPO model's correct answers, lr 1e-5 | 46.8 – 49.1% | 38.5 – 39.5 |
| same + general data 1:1 | 47.4% | 39.8 |
| same + general data 3:1 | 46.2% | 38.1 |

- SFT on its own answers forgot like regular SFT at 3e-5 but like RL at 1e-5, so it looks like learning rate was the issue
- Noise didn't make either method forget more, but it harmed GRPO's math learning
- Mixing general data didn't help SFT on the human solutions
- SFT on the GRPO model's answers forgot as little as RL

## Caveats
- Small scale - 0.5B model, a few learning rates, one run per setting
- Benchmarks were capped at 250 questions, so differences of 1-2 points are noise
- SFT on its own answers used a fixed set generated once from the base model rather than resampling from the model during training like the paper's 1-0 Reinforce
