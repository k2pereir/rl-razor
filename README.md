# rl-razor

Reproducing results from [RL's Razor: Why Online Reinforcement Learning Forgets Less](https://arxiv.org/abs/2509.04259) on a small scale to fine-tune Qwen2.5-0.5B-Instruct on GSM8K math problems with both SFT and GRPO

The paper's claim is the fine-tuning with reinforcement learning teaches a model a new task while forgetting less of what it already knew than supervised fine tuning. It also says the mount of forgetting can be predicted by how far the model's outputs drift from the original model (KL divergence).

Here I fine trained Qwen2.5-0.5B-Instruct on GSM8K math problems with both SFT and GRPO. Forgetting was then measured on six unrelated benchmarks - HellaSwag, TruthfulQA, MMLU, Winogrande, IFEval and HumanEval

### file breakdown
gsm8k.py - loads GSM8K, builds prompts, extracts and grades answers
train.py - fine tunes with either SFT or GRPO
eval.py - measures GSM8K accuracy, KL from base model, and benchmark scores
plot.py - makes kl.png and tradeoff.png
peek.py - lets you peek at a few model results

### results
![Trade-off between new-task accuracy and prior-task score](tradeoff.png)
| Run | GSM8K accuracy | Avg. benchmark score |
|---|---|---|
| Base model | 45.6% | 39.8 |
| GRPO, lr 1e-6 | 49.6 – 55.3% | 38.1 – 39.5 |
| GRPO, lr 3e-6 | 33.4 – 46.3% | 39.3 – 40.7 |
| GRPO, lr 1e-5 | collapsed (see below) | not evaluated |
| SFT, lr 1e-5 | 29.1 – 32.0% | 36.8 – 37.9 |
| SFT, lr 3e-5 | 15.2 – 22.7% | 33.1 – 35.5 |
| SFT, lr 1e-4 | 5.8 – 10.4% | 27.2 – 29.4 |

SO WHAT HAPPENED?!
- GRPO learned without forgetting - it looks like the most stable run raised GSM8K accuracy by about 10 points and its benchmark scores didn't stray too much, this matched the paper
- SFT forgot and forgot more at higher learning rates - benchmark scores dropped 2, 6 and 12 points
- SFT also got worse at GSM8K - It trained on GSM8K's human-written solutions which are short, the model learned to copy that style and its reasoning suffered because of that. Might have been better to have another model evaluate the questions and train off that instead
- GRPO was unstable at higher learning rates - At 1e-5 it collapsed right after warmup and at 3e-6 the reward stalled and drifted back down
