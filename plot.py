import glob, json, os
import numpy as np
import matplotlib.pyplot as plt

base = json.load(open("results/base.json"))
points = []
for f in glob.glob("results/*/*.json"):
  r = json.load(open(f))
  r["method"] = os.path.basename(os.path.dirname(f)).split("_")[0]
  points.append(r)
os.makedirs("plots", exist_ok=True)
colors = {"sft": "tab:pink", "grpo": "tab:green"}
methods = sorted(set(p["method"] for p in points))

# new task vs old task score
plt.figure()
for m in methods:
  pts = [p for p in points if p["method"] == m]
  plt.scatter([p["gsm8k_acc"] for p in pts], [p["bench_avg"] for p in pts], c=colors.get(m), label=m.upper())
plt.scatter(base["gsm8k_acc"], base["bench_avg"], c="black", marker="*", s=200, label="base")
plt.xlabel("GSM8K accuracy (new task)")
plt.ylabel("Avg. benchmark score (prior tasks)")
plt.legend()
plt.savefig("plots/tradeoff.png", dpi=150)

# KL vs old task score
plt.figure()
everything = points + [base]
x = np.array([p["kl"] for p in everything])
y = np.array([p["bench_avg"] for p in everything])
fit = np.poly1d(np.polyfit(x, y, 2)) # paper did a quadratic fit
r2 = 1 - ((y - fit(x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
for m in methods:
  pts = [p for p in points if p["method"] == m]
  plt.scatter([p["kl"] for p in pts], [p["bench_avg"] for p in pts], c=colors.get(m), label=m.upper())
plt.scatter(base["kl"], base["bench_avg"], c="black", marker="*", s=200, label="base")
xs = np.linspace(0, x.max(), 100)
plt.plot(xs, fit(xs), "k--", label=f"quadratic fit (R² = {r2:.2f})")
plt.xlabel("KL(base || model) on GSM8K")
plt.ylabel("Avg. benchmark score (prior tasks)")
plt.legend()
plt.savefig("plots/kl.png", dpi=150)

print("Saved plots/tradeoff.png and plots/kl.png. R² =", round(r2, 2))
