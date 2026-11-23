# Docs

| File | Contents |
|---|---|
| `EXPERIMENTS.md` | **Start here.** Overall shape: questions, settings, status, findings, where results live |
| `PLAN.md` | Phases and checklist |
| `DECISIONS.md` | Open research decisions, implementation choices |
| `RUNNING.md` | Setup, tests, sweeps |
| `EXPERIMENT_LOG.md` | Experiments run, results, to-do |
| `RELATED_WORK.md` | Reading list |
| `proposal/How_Far_Can_You_Trust_a_Dream.pdf` | Proposal |

## Glossary
| Term | Meaning |
|---|---|
| π₀ | Reference policy, behavior-cloned on the offline data. Curves start at π = π₀, d = 0 |
| d | √KL(π ‖ π₀) over trajectories. Dynamics cancel: d² = E_π[Σ_t KL(π(·\|s_t) ‖ π₀(·\|s_t))] |
| d\* | d at peak true return |
| N | Offline dataset size in transitions (s, a, r, s'). Fits both the world model and π₀ |
| S | Number of states (FrozenLake: map tiles; 64 / 144 / 256 for 8x8 / 12x12 / 16x16) |
| Exploited band | Range of N where most seeds peak then fall. Below: no reward in data. Above: converges to optimum |
| Imagined / true return | Return in the frozen world model / in the real env |
| Exploited | True return ends a set margin below its peak |
| δ | One-step model error TV(P̂(·\|s,a), P(·\|s,a)), as a quantile over visited (s, a) |
| Fill rule | Model's prediction for (s, a) never seen in data: `self`, `uniform`, `nearest`, `optimistic`, `hole` |
| Safe horizon | H ≈ √(ε/δ): rollout length past which theory predicts exploitation |
