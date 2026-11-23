# FrozenLake 8×8 world-model exploitation — results

Setup: slippery FrozenLake 8×8, γ=0.99, 200-step limit. Data = optimal policy + 20% random actions. Count-MLE dynamics, unseen (s,a) → uniform next state; reward and terminals known (all error is dynamics error). π0 = BC (add-0.1). Optimiser = policy mirror descent in the frozen model (η=0.05). Every iterate evaluated exactly in both MDPs. d = √(Σ_t E KL(π‖π0)) on true-env trajectories. 30 seeds per cell.

## Main sweep

| N | seen (s,a) | R(π0) | peak true | d* (±SE) | true at end | imagined at end | exploited | R² log / quad (pooled seeds) | R² log / quad (seed-mean curve) |
|---|---|---|---|---|---|---|---|---|---|
| 500 | 0.37 | 0.133 | 0.193 | 1.55 ± 0.15 | 0.099 | 0.605 | 0.93 | 0.10 / 0.01 | 0.89 / 0.70 |
| 1,000 | 0.48 | 0.150 | 0.218 | 1.76 ± 0.19 | 0.101 | 0.638 | 0.93 | 0.17 / 0.08 | 0.96 / 0.85 |
| 2,000 | 0.58 | 0.157 | 0.239 | 1.52 ± 0.10 | 0.087 | 0.634 | 0.97 | 0.34 / 0.25 | 0.94 / 0.86 |
| 5,000 | 0.68 | 0.158 | 0.290 | 2.05 ± 0.07 | 0.168 | 0.555 | 0.80 | 0.53 / 0.52 | 0.84 / 0.98 |
| 10,000 | 0.75 | 0.162 | 0.328 | 2.47 ± 0.09 | 0.250 | 0.508 | 0.53 | 0.74 / 0.80 | 0.90 / 0.99 |
| 20,000 | 0.81 | 0.163 | 0.370 | 2.98 ± 0.07 | 0.342 | 0.462 | 0.10 | 0.92 / 0.96 | 0.98 / 1.00 |
| 50,000 | 0.87 | 0.162 | 0.394 | 3.33 ± 0.03 | 0.390 | 0.437 | 0.00 | 0.98 / 0.99 | 0.99 / 1.00 |
| 100,000 | 0.91 | 0.163 | 0.402 | 3.36 ± 0.01 | 0.401 | 0.423 | 0.00 | 0.99 / 1.00 | 0.99 / 1.00 |

True optimum (discounted): 0.412.

Power law over exploited cells (holding out N=10,000): d* ∝ N^0.10; predicted d*=2.05, observed 2.47 ± 0.09. Peak gain (R_peak−R0) ∝ N^0.34; predicted peak 0.318, observed 0.328 ± 0.005.

## Unseen-fill ablation

| fill | N | peak true | d* | true at end | imagined at end | exploited |
|---|---|---|---|---|---|---|
| hole | 500 | 0.199 | 1.66 | 0.103 | 0.599 | 0.90 |
| self | 500 | 0.181 | 1.43 | 0.102 | 0.599 | 0.80 |
| uniform | 500 | 0.193 | 1.55 | 0.099 | 0.605 | 0.93 |
| hole | 2,000 | 0.242 | 1.55 | 0.089 | 0.632 | 0.97 |
| self | 2,000 | 0.239 | 1.50 | 0.089 | 0.632 | 0.97 |
| uniform | 2,000 | 0.239 | 1.52 | 0.087 | 0.634 | 0.97 |
| hole | 10,000 | 0.329 | 2.49 | 0.256 | 0.502 | 0.53 |
| self | 10,000 | 0.329 | 2.49 | 0.256 | 0.502 | 0.53 |
| uniform | 10,000 | 0.328 | 2.47 | 0.250 | 0.508 | 0.53 |

## Safe-horizon check

Theory predicts exploitation once the effective horizon exceeds √(ε/δ), i.e. when (1/(1−γ))·√δ > √ε. If so, the fraction of exploited seeds should collapse onto one curve in x = (1/(1−γ))·√δ across γ, with a common threshold.

Spearman(drop, x) = 0.23; Spearman(drop, δ alone) = 0.93; Spearman(drop, Hδ) = 0.48.

50%-exploited threshold in x per γ (a constant threshold supports the theory; it implies √ε): γ=0.9: 2.45, γ=0.95: 4.54, γ=0.98: 12.56, γ=0.99: 32.02

## Does ensemble disagreement find d* without real rollouts?

Rule: stop at argmax_k [R_img(k) − λ·U(k)], U = bootstrap-ensemble TV disagreement on imagined occupancy; λ=562 tuned on N=2,000 only. Regret = peak true return − true return at the stopping point.

| N | regret: disagreement rule | regret: optimise to end | regret: stay at π0 |
|---|---|---|---|
| 500 | 0.025 | 0.094 | 0.060 |
| 1,000 | 0.022 | 0.118 | 0.068 |
| 2,000 | 0.019 | 0.152 | 0.082 |
| 5,000 | 0.015 | 0.122 | 0.132 |
| 10,000 | 0.009 | 0.078 | 0.166 |
| 20,000 | 0.006 | 0.027 | 0.207 |
| 50,000 | 0.000 | 0.003 | 0.231 |
| 100,000 | 0.000 | 0.000 | 0.239 |
