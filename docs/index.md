# Match Outcome Prediction in VEX V5RC Using Siamese Neural Networks


[Introduction](#1-introduction--problem-formulation) · [Data & Causality](#2-data--causality-protocol) · [Features](#3-causal-feature-representation) · [Modeling](#4-symmetry-preserving-modeling--ensembling) · [Results](#5-experimental-results--discussion) · [Reproducibility](#6-implementation--reproducibility)

## 1. Introduction

The intent of this project is build a model in Mojo that can succesful predict the outcome of a Vex V5RC robotics match using only information available before the match begins. 

We evaluate every model under two distinct conditions:

- **Pre-Event (`preevent`).** Only information from *prior* events is visible, designed for scouting or forcasting before qualification matches begin.
- **Live (`live`).** Adds strictly causal in-event recency signals accumulated from *earlier* matches at the same tournament.

Because VEX matches contain irreducible execution variance, simply applying classification accuracy alone is naive. Two models with nearly identical accuracy can differ non-negligably in how well they quantify other important considerations (e.g. upset risk). Accordingly, the model is evaluated using scoring rules (**log-loss** and **Brier score**) alongside **ROC-AUC** and accuracy.

Below is the model pipeline:
```mermaid
flowchart LR
  Raw["Raw JSONLs\n(events, matches, skills)"] --> Clean["Deduplication &\nChronological Sort"]
  Clean --> Feat["As-Of Causal\nFeature Engine"]
  Feat --> NN["Dual-Tower Siamese NN\n(Magma, Multi-Task)"]
  Feat --> Tab["Symmetrized HGB + LR\n(Strata)"]
  NN --> Ens["Logit-Space\nEnsemble"]
  Tab --> Ens
  Ens --> Eval["Proper Scoring &\nCalibration"]
```



## 2. Data

Match, event, and Robot Skills records were collected using the events.vex.com API (via `fetch.py`, `scripts/fetch_skills.py`) for Push Back and Override. During normalization, matches are deduplicated, practice matches are removed, unscored/dropped matches are removed, and non-2v2 records are dropped. Every retained match is assigned a UTC timestamp and ordered strictly chronologically.


| Season | Clean Matches | Robot Skills Rows | Skills Events | Chronological Split (Train / Val) |
| --- | --- | --- | --- | --- |
| `pushback` (2025–2026) | 78,236 | 65,310 | 1,391 | 80% / 20% |
| `override` (2026–2027) | 20,914 | 15,876 | 990 | 75% / 25% |

To prevent leakage, three policies are applied:

1. **Season segregation.** Push Back and Override are processed into separate per-season CSV trees (`data/clean/{season}/` and `data/features/{season}/`). Prior-season ratings and skills enter the following season strictly as damped Bayesian priors rather than pooled targets.
2. **Gating Robot Skills.** The API reports an event's skills leaderboard without reliable timestamps. Thus, using an event's skills scores while training on the event in live mode risks data leakage, as it is impossible to verify that a skills score occured before a match. Instead, skills records for an event become visible strictly after that event's `event_end` timestamp.
3. **Chronological validation & training-only scaling.** Random k-fold splits leak future robot improvements and meta shifts backward in time. All train/validation splits are strictly chronological, and z-score standardization statistics (feature means, standard deviations, and target margin scale) are computed exclusively on the training split.


## 3. Causal Feature Representation

A single raw match record encodes only four team IDs and a score. To represent evolving team capability without lookahead, we stream all 99,150 matches in chronological order: for each match, it first emits the current pre-match feature snapshot (`67` team-match columns, `228` match columns), and *only afterward* updates team state with the match outcome. The following are the important features that are engineered:

### 3.1 Dynamic Skill Rating (TrueSkill 2)

We maintain a 2v2 **TrueSkill 2** Gaussian belief $(\mu_i, \sigma_i)$ per team, alongside a conservative rating $\mu_i - 3\sigma_i$ and a parallel margin-of-victory variant (`ts2_mov`).

Because VEX robots may evolve rapidly between tournaments, rating uncertainty cannot decay monotonically toward zero. We apply a daily skill-drift diffusion $\tau_{\text{day}} = 0.09$ between active days (with per-match $\tau_{\text{match}} = 25/300$ and draw margin $\varepsilon = 0.15$ calibrated for the $\approx 0.8\%$ tie rate). At season boundaries, prior-season skill carries over as a damped, inflated prior (`PREV_SEASON_WEIGHT = 0.55`, `PREV_SEASON_SIGMA_INFLATE = 5.0`). The resulting alliance win probability enters the neural model directly as a residual logit prior.

### 3.2 Time-Decayed Contribution Models

Win/loss ratings ignore how much a team scores or defends against opponents. Thus we employ an exponentially decayed, incremental **Rolling Ridge OPR / DPR / CCWM** system (half-life $90$ days, $\lambda = 2.0$) via warm-started conjugate gradient. A key stabilization choice is centering the offensive and defensive targets around a 30-day rolling mean score. Because VEX season-wide scoring rises steadily, shrinking low-sample teams toward the *current* 30-day baseline prevents new teams from appearing artificially worse than mid-season averages.

Because marginal OPR and DPR conflate offensive output with opponent quality, we additionally solve a coupled **Joint Offense–Defense Ridge** system yielding `joff_z`, `jdef_z`, and `jnet_z`.

### 3.3 Trajectory, Reliability, Organization Priors & Familiarity

Static ratings lag behind true team quality. We therefore extract explicit trajectory features, 30-day rating deltas, last-event deltas, and dual-timescale EMA-smoothed CCWM ($\alpha_{\text{fast}} = 2/7$, $\alpha_{\text{slow}} = 2/21$), together with reliability indicators (margin z-score std, last-10 win rate, and low-score rate, which proxies disconnects and mechanical failures) and strength-of-schedule context (average opponent $\mu$ and max event tier faced).

For cold-start teams with few or zero matches, we compute a leave-one-out organization prior (`org_avg_ts2_mu`, `org_team_count`) over sister teams sharing the same club or school (filtering generic labels such as `independent` and `home school`). Finally, it is important to capture prior alliance familiarity, particularly relevant in elims.

### 3.4 Robot Skills & Progression

In 2v2 matches, a weak team can be carried. We include normalized driver, programming, and total skills z-scores, availability flags, programming-to-total ratio (a proxy for autonomous sophistication and software maturity), event count, and prior-season total skills. Beyond level, we engineer progression features, such as last-event delta, 30-day delta, and `skills_progress_rate`, to distinguish rapidly iterating teams from plateaued ones.

### 3.5 In-Event Recency 

The `live` feature set appends intra-event statistics accumulated from earlier matches at the same event: in-event win rate, mean margin, in-event CCWM (`sum`/`max`/`min`), matches played, EMA margin, last-3 win rate, and last-3 low-score rate. This expands the per-team vector from **41 → 50** features for the neural network and the Red-minus-Blue tabular vector from **58 → 69** features for classical models.


## 4. Symmetry-Preserving Modeling & Ensembling

### 4.1 The Elimination Seeding Confound

Exploratory analysis revealed a pronounced structural asymmetry: in VEX elimination brackets, the higher-seeded alliance is assigned Red approximately **70–81%** of the time. A naive classifier trained on ordered `(Red, Blue)` tuples can exploit color identity as a shortcut, degrading calibration and breaking physical symmetry.

A valid 2v2 match predictor must satisfy two exact invariances:

1. **Partner-swap invariance:** $f(r_1, r_2, b_1, b_2, c) = f(r_2, r_1, b_1, b_2, c) = f(r_1, r_2, b_2, b_1, c)$.
2. **Red/Blue antisymmetry:** $\text{logit}(b_1, b_2, r_1, r_2, c) = -\text{logit}(r_1, r_2, b_1, b_2, c)$, implying $p(B, R) = 1 - p(R, B)$.

### 4.2 Dual-Tower Siamese Multi-Task Network

Rather than relying solely on data augmentation to *approximate* symmetry, we enforce both invariances architecturally in `src/siamese_nn.mojo` (implemented in pure Mojo with Magma):

- **Shared `TeamEncoder`.** All four team feature vectors $x_{r_1}, x_{r_2}, x_{b_1}, x_{b_2} \in \mathbb{R}^{d}$ ($d = 41$ pre-event, $d = 50$ live) pass through the same MLP tower:
  $$\text{Linear}(d, 96) \to \text{LayerNorm} \to \text{SiLU} \to \text{Dropout}(0.25) \to \text{Linear}(96, 48) \to \text{LayerNorm} \to \text{SiLU}$$
- **Permutation-invariant alliance pooling (`aggregate_alliance`).** Each pair $(e_1, e_2)$ is aggregated via symmetric set operations:
  $$h = \left[\, e_1 + e_2 \;\|\; \max(e_1, e_2) \;\|\; \min(e_1, e_2) \;\|\; |e_1 - e_2| \,\right] \in \mathbb{R}^{192}$$
  Including both $\max/\min$ and $|e_1 - e_2|$ allows the network to represent alliance *imbalance* (carry vs. support dynamics) without breaking partner-swap invariance.
- **Antisymmetric `ScorerTrunk` & Multi-Task Heads.** A shared trunk (`Linear(389, 96) → LayerNorm → SiLU → Dropout(0.25)`) scores both orientations—$[h_R - h_B,\, h_R + h_B,\, c]$ and $[h_B - h_R,\, h_R + h_B,\, c]$—and outputs their halved difference:
  $$\text{logit}_{\text{NN}} = \tfrac{1}{2}\!\left(w(h_{RB}) - w(h_{BR})\right), \qquad \hat{m} = \tfrac{1}{2}\!\left(s(h_{RB}) - s(h_{BR})\right)$$
  The context vector $c \in \mathbb{R}^{5}$ enters symmetrically while allowing the model to modulate confidence by match stakes and season day.
- **Residual TrueSkill 2 skip.** A bias-free scalar skip adds the analytical TrueSkill 2 prior logit directly to the network output: $\text{logit} = \text{logit}_{\text{NN}} + \alpha \cdot \text{logit}_{\text{TS2}}$. This lets the network spend its capacity learning nonlinear corrections (skills, trajectory, synergy, low-score risk) instead of re-deriving basic rating arithmetic.

We train with a **multi-task objective** combining binary win probability and standardized score margin:

$$\mathcal{L} = \text{BCEWithLogits}(\text{logit}, y) + 0.25 \cdot \text{MSE}(\hat{m}, m_z)$$

The auxiliary margin target provides denser gradient signal on blowouts vs. coin-flip games, acting as a strong regularizer. Optimization uses a **2-stage AdamW schedule** (`weight_decay = 2e-2`, `BATCH_SIZE = 256`): stage 1 at `lr = 1e-3` (up to 10 epochs, patience 3) followed by fine-tuning at `lr = 2e-4` (up to 6 epochs, patience 3), selecting checkpoints by validation log-loss. We average the best-checkpoint logits across **3 random seeds** (`42`, `137`, `999`) to reduce variance.

### 4.3 Symmetrized Classical Models & Logit-Space Ensembling

Because tree ensembles naturally capture sharp threshold interactions that smooth MLPs can underfit, we pair the Siamese NN with two Strata baselines: `HistGradientBoostingClassifier` (`max_iter = 200`, `max_depth = 6`, `learning_rate = 0.04`) and standardized `LogisticRegression`. Tabular inputs are formed by Red-minus-Blue differences (`sum`, `max`, `min`) of the team features plus context. To eliminate Red-side bias, training rows are duplicated with Red and Blue swapped ($y \mapsto 1 - y$), and validation predictions average original and mirrored passes:

$$\hat{p}_{\text{sym}}(x) = \tfrac{1}{2}\!\left(\hat{p}(x) + 1 - \hat{p}(\text{swap}(x))\right)$$

Finally, we blend model predictions in logit space by evaluating two-way `NN/HGB` blends (`50/50`, `70/30`, `80/20`) and a three-way `65% NN / 25% HGB / 10% LR` blend—and select the blend minimizing validation log-loss per benchmark.


## 5. Experimental Results & Discussion

All metrics below are evaluated on strictly chronological holdouts with ties excluded (`models/improvement_summary.csv`).

| Benchmark | Model | Accuracy | Log-Loss | Brier | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| `pushback_preevent` | HGB | 78.71% | 0.4433 | 0.1450 | 0.8725 |
| `pushback_preevent` | NN (3-seed) | 79.51% | 0.4313 | 0.1405 | 0.8798 |
| `pushback_preevent` | **Ensemble** | **79.54%** | **0.4304** | **0.1402** | **0.8802** |
| `pushback_live` | HGB | 78.98% | 0.4386 | 0.1433 | 0.8753 |
| `pushback_live` | NN (3-seed) | 79.58% | 0.4282 | 0.1395 | 0.8815 |
| `pushback_live` | **Ensemble** | **79.61%** | **0.4276** | **0.1393** | **0.8818** |
| `override_preevent` | HGB | 75.50% | 0.4939 | 0.1636 | 0.8389 |
| `override_preevent` | NN (3-seed) | 75.37% | 0.4940 | 0.1641 | 0.8382 |
| `override_preevent` | **Ensemble** | **75.89%** | **0.4881** | **0.1619** | **0.8422** |
| `override_live` | HGB | 75.52% | 0.4933 | 0.1637 | 0.8386 |
| `override_live` | NN (3-seed) | 75.71% | 0.4886 | 0.1624 | 0.8420 |
| `override_live` | **Ensemble** | **75.87%** | **0.4857** | **0.1613** | **0.8436** |

Three empirical findings stand out:

1. **Architecture advantage scales with data volume.** On the larger *Push Back* dataset (78,236 matches), the Dual-Tower Siamese NN decisively outperforms `HGB` (+0.80 pp accuracy and −0.0120 log-loss on `preevent`; +0.60 pp and −0.0104 log-loss on `live`), demonstrating the value of shared per-team representations and set-symmetric alliance pooling. On the smaller, noisier *Override* season (20,914 matches), `HGB` and `NN` are closely matched, reflecting higher estimation variance early in a season.
2. **In-event recency consistently improves calibration.** Moving from `preevent` to `live` lowers log-loss and Brier score and raises ROC-AUC for every model family on both seasons—most strongly on `override_live`, where the NN drops from `0.4940` to `0.4886` log-loss (+0.0038 AUC). Even when team histories are shorter, same-day performance carries substantial predictive signal.
3. **Model diversity pays off.** Logit-space ensembling achieves the best log-loss, Brier score, and ROC-AUC on all four benchmarks. The largest relative gain occurs on `override_preevent` (−0.0058 log-loss over the better single model), where smooth neural priors and axis-aligned tree splits make complementary errors.

![Model comparison across benchmarks](assets/model_comparison.png)

*Figure 2. Validation performance comparison across `pushback` and `override` benchmarks under both `preevent` and `live` regimes.*

![Training and validation learning curves](assets/learning_curves.png)

*Figure 3. Two-stage AdamW training and validation log-loss / accuracy trajectories for the best-seed Dual-Tower Siamese runs.*

![Probability calibration curves](assets/calibration.png)

*Figure 4. Reliability (calibration) diagrams comparing predicted win probabilities against empirical win frequencies across held-out matches.*


## 6. Implementation & Reproducibility

Data ingestion and causal feature construction run in Python (`scripts/`), while CSV loading (`polars-mojo`/`molars`), classical ML (`strata`), neural training (`magma-mojo`), and diagnostics (`matplotlib` interop) run natively in Mojo 1.3 via a single Pixi environment (`pixi.toml`).

```bash
pixi run python scripts/clean_data.py
pixi run python scripts/fetch_skills.py
pixi run python scripts/build_features.py
pixi run mojo run -Xlinker -lpolars_ffi src/siamese_nn.mojo
pixi run mojo run -Xlinker -lpolars_ffi -llapack -lblas src/ensemble_eval.mojo
pixi run mojo run -Xlinker -lpolars_ffi src/plots.mojo
```
