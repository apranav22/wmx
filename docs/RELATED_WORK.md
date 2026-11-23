# Related work

From the proposal's references and the Zotero "RLFM Project" collection.

## Core
| Paper | Why |
|---|---|
| Gao, Schulman, Hilton 2023. *Scaling laws for reward model overoptimization.* [2210.10760](https://arxiv.org/abs/2210.10760) | The template: gold reward vs d = √KL |
| Bhamidipaty et al. 2026. *Imperfect world models are exploitable.* [2605.15960](https://arxiv.org/abs/2605.15960) | Safe horizon √(ε/δ); the theory we test |
| Timor et al. 2026. *On training in imagination.* [2605.06732](https://arxiv.org/abs/2605.06732) | Splits the return gap into dynamics and reward terms |
| Kieto 2026. *Learning in dreams, winning in reality.* [2610.08033](https://arxiv.org/abs/2610.08033) | The failure at scale |
| Skalse et al. 2022. *Defining and characterizing reward hacking.* [2209.13085](https://arxiv.org/abs/2209.13085) | Formal framing of proxy exploitation |

## Model-based RL: settings and baselines
| Paper | Why |
|---|---|
| Hafner et al. 2025. *DreamerV3.* [2301.04104](https://arxiv.org/abs/2301.04104) | RSSM for the Crafter arm |
| Hafner 2021. *Crafter.* [2109.06780](https://arxiv.org/abs/2109.06780) | Phase 2 environment |
| Hafner, Yan, Lillicrap 2025. *Dreamer 4.* [2509.24527](https://arxiv.org/abs/2509.24527) | Imagination-only training at scale |
| Janner et al. 2019. *MBPO.* [1906.08253](https://arxiv.org/abs/1906.08253) | Short rollouts to limit compounding error |
| Yu et al. 2020. *MOPO.* [2005.13239](https://arxiv.org/abs/2005.13239) | Uncertainty penalty; our penalty sweep |
| Sun et al. 2023. *Model-Bellman inconsistency (MOBILE).* ICML | Alternative uncertainty penalty |
| Li, Krause, Hutter 2025. *Uncertainty-aware robotic world model.* [2504.16680](https://arxiv.org/abs/2504.16680) | Ensemble uncertainty on real robots |
| Kostrikov et al. 2022. *IQL.* [2110.06169](https://arxiv.org/abs/2110.06169) | Model-free reference line (MuJoCo) |

## World models as policy evaluators
| Paper | |
|---|---|
| Yang et al. 2024. *UniSim.* [2310.06114](https://arxiv.org/abs/2310.06114) | |
| Li et al. 2025. *WorldEval.* [2505.19017](https://arxiv.org/abs/2505.19017) | |
| Quevedo et al. 2025. *WorldGym.* [2506.00613](https://arxiv.org/abs/2506.00613) | |
| *Evaluating robot policies in a world model.* [site](https://world-model-eval.github.io/abstract.html) | |
| Sharma et al. 2026. *World-Gymnast.* [2602.02454](https://arxiv.org/abs/2602.02454) | |
| Yu et al. 2026. *OpenWAM.* [2610.07922](https://arxiv.org/abs/2610.07922) | |

## JEPA world models (LeWM / Push-T arm)
| Paper | Why |
|---|---|
| Maes et al. 2026. *LeWorldModel.* [2603.19312](https://arxiv.org/abs/2603.19312) | CEM planner on latent goal distance |
| Zhou et al. 2024. *DINO-WM.* | Planning on frozen visual features |
| Yan et al. 2026. *Is forward prediction enough?* | Physical-state grounding for JEPA WMs |
| Assran et al. 2023. *I-JEPA.* [2301.08243](https://arxiv.org/abs/2301.08243) | JEPA objective |

## Scaling-law fitting
| Paper | Why |
|---|---|
| Kaplan et al. 2020. [2001.08361](https://arxiv.org/abs/2001.08361) | Power-law fits |
| Hoffmann et al. 2022. *Chinchilla.* [2203.15556](https://arxiv.org/abs/2203.15556) | Joint data × size fits |
| Porian et al. 2024. [2406.19146](https://arxiv.org/abs/2406.19146) | Fit choices change exponents |
| Muennighoff et al. 2023. [2305.16264](https://arxiv.org/abs/2305.16264) | Data-constrained scaling |
| Hernandez et al. 2021. [2102.01293](https://arxiv.org/abs/2102.01293) | Transfer scaling |
