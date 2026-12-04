# Autonomous Drone Navigation and Payload Release Using Advantage Actor-Critic

**Omar Alejandro Garcia Alcantara**
Dept. of Electrical & Computer Engineering, University of New Mexico
ME 561 Final Project

📄 [Paper (PDF)](docs/ME561_Final_Project2.pdf) · 🖥️ [Slides (PDF)](docs/slides.pdf)

![Title slide](docs/figures/slide01_title.png)

## Abstract

We study a simulated quadrotor that must fly to a bullseye and release ten passively descending sensors in one irreversible decision, scored only by where they land, optionally in airspace shared with a moving obstacle on an intercept course. With vanilla advantage actor-critic (A2C) we isolate three interacting factors: dense potential-based progress shaping, the generalized advantage estimation (GAE) parameter λ under an undiscounted objective, and a 14-stage spawn-ring curriculum that leaves the reward unchanged. In free airspace all 15 runs reach 100% success on unseen test episodes; the curriculum cuts the episodes needed to reach 60% validation success by 1.80–2.17×, and shaping with λ = 0.95 halves the release time and uses 1.5–1.6× fewer environment steps. With the obstacle, sparse Monte Carlo A2C with the curriculum is the most reliable (74.3 ± 4.9% success, no timeouts), shaping with GAE collides least (4.7 ± 3.8%) but is bimodal across seeds (58.3 ± 30.9% success), and shaping under Monte Carlo returns is worst (43.7 ± 18.9%). With three seeds per configuration these differences are suggestive rather than significant, but they show that shaping gains measured on straight-line flight need not transfer to tasks that require detours.

## Drone navigation and Payload Release

> **Research question:** how do shaping, credit horizon and curriculum learning behave when one release decides everything?

Our task is motivated by battery-free sensors that, like dandelion seeds, settle passively after being released from altitude (Iyer et al., 2022). A drone carries ten of them to a target and releases them once; afterwards no action can change where they land, and the only goal-directed feedback is a score computed at touchdown.

**Contributions.** (i) A planar delivery task on full 3D MuJoCo physics (Todorov et al., 2012) with a hybrid continuous/binary action, a passive 10-sensor descent and an intercepting obstacle, in which shaping can be switched off and an unshaped return keeps shaped and sparse agents comparable. (ii) A vanilla A2C learner written in PyTorch and NumPy with every stabilization detail documented. (iii) A controlled study of 24 training runs, evaluated on 2,400 unseen test episodes.

## 3D MuJoCo physics, planar decisions

![3D MuJoCo physics, planar decisions](docs/figures/slide03_environment.png)

We model delivery as a finite-horizon episodic Markov decision process $`(\mathcal{S}, \mathcal{A}, P, R, \gamma)`$ with decision steps $`t \in \{0, \ldots, T_{\max} - 1\}`$, $`T_{\max} = 550`$. Each step lasts $`\Delta t = 25`$ ms (five 5-ms physics steps), giving a 13.75 s horizon. The bullseye $`\mathbf{p}^*`$ is the world origin, the drone flies at $`z_{\mathrm{ref}} = 10`$ m, and it carries $`m = 10`$ sensors.

### MDP: 13-D state, hybrid action, terminal reward

With one NIFO slot, the state $`s_t \in \mathbb{R}^{13}`$ stacks a 7-dimensional ego block and a 6-dimensional NIFO slot:

```math
s_t = \begin{bmatrix} s_{\mathrm{ego},t} \\ s_{\mathrm{nifo},t} \end{bmatrix}, \qquad s_{\mathrm{ego},t} = \big[\, \mathbf{p}_{d,t}^{\top},\ \mathbf{v}_{d,t}^{\top},\ d_{\mathrm{car},t},\ \tau_t,\ \rho_t \,\big]^{\top}, \qquad\qquad (1)
```

The action $`a_t = [\mathbf{a}_{\mathrm{thr},t}^{\top}, a_{\mathrm{rel},t}]^{\top}`$ combines a normalised horizontal acceleration $`\mathbf{a}_{\mathrm{thr},t} \in [-1, 1]^2`$ and a release gate $`a_{\mathrm{rel},t} \in \{-1, +1\}`$; the payload is released if $`a_{\mathrm{rel},t} > 0`$ and $`d_{\mathrm{car},t} = 1`$.

With $`\kappa_t = \mathrm{clip}(1 - c_t^{\min}/m_{\mathrm{safe}}, 0, 1)`$, every step pays

```math
r_{\mathrm{step},t} = -\,c_v\big[\lVert \mathbf{v}^{\mathrm{3D}}_{t+1} \rVert_2 - v_{\max}\big]_+ - c_{\mathrm{prox}}\,\kappa_t^2 + c_{\mathrm{prog}}(\rho_t - \rho_{t+1}), \qquad\qquad (4)
```

where $`[x]_+ = \max(0, x)`$. The last term is the progress shaping, $`c_{\mathrm{prog}} \in \{0, 2\}`$; over an episode of $`T`$ steps it telescopes,

```math
R_{\mathrm{prog}} = \sum_{t=0}^{T-1} c_{\mathrm{prog}}(\rho_t - \rho_{t+1}) = c_{\mathrm{prog}}(\rho_0 - \rho_T), \qquad\qquad (5)
```

which equals $`\Phi(s_T) - \Phi(s_0)`$ for $`\Phi(s) = -c_{\mathrm{prog}}\,\rho`$: potential-based shaping (Ng et al., 1999) with $`\gamma = 1`$.

On termination, the sensors land at $`\mathbf{P} = \{\mathbf{p}_i\}_{i=1}^{m}`$, and the bullseye metric $`M(\mathbf{P}) = \frac{1}{m}\sum_i \lVert \mathbf{p}_i - \mathbf{p}^* \rVert_2`$ is the mean miss distance. The terminal reward is

```math
r_{\mathrm{term}} = -w\,M(\mathbf{P}) - P_{\mathrm{coll}}\,\mathbb{I}_{\mathrm{coll}} - P_{\mathrm{forced}}\,\mathbb{I}_{\mathrm{forced}\wedge\neg\mathrm{coll}}, \qquad\qquad (6)
```

with $`w = 10`$, $`P_{\mathrm{coll}} = 25`$ and $`P_{\mathrm{forced}} = 5`$, and $`r_t = r_{\mathrm{step},t} + \mathbb{I}_{\mathrm{term},t}\, r_{\mathrm{term}}`$. Because a shaped agent ($`c_{\mathrm{prog}} = 2`$) collects up to $`R_{\mathrm{prog}} \approx 2\rho_0 \approx +15`$ purely by flying from the 7–8 m ring to the bullseye, raw $`R_{\mathrm{total}}`$ is not comparable between shaped and sparse configurations. We therefore evaluate all agents on the *unshaped task return*,

```math
R_{\mathrm{unsh}} = R_{\mathrm{total}} - R_{\mathrm{prog}}, \qquad\qquad (7)
```

which scores every policy exclusively on delivery accuracy, flight-envelope violations, and obstacle safety.

## A2C with a spawn-ring curriculum

![A2C with a spawn-ring curriculum](docs/figures/slide05_a2c_curriculum.png)

The drone spawns at a uniformly random angle and a radius drawn uniformly from ring $`k`$ of the ladder $`[0.5+0.5k,\ 1.5+0.5k]`$ m, $`k = 0, \ldots, 13`$, which ends at the full 7–8 m task ring. An episode is a success if

```math
\mathrm{succ} = \mathbb{I}\big[M(\mathbf{P}) \le 1\,\mathrm{m}\big] \cdot (1 - \mathbb{I}_{\mathrm{forced}}) \cdot (1 - \mathbb{I}_{\mathrm{coll}}). \qquad\qquad (8)
```

The curriculum advances to stage $`k + 1`$, and clears its window, once the last 100 episodes reach a success rate of at least 0.6. NIFOs switch on at stage $`k = 3`$ (2.0–3.0 m); because a crash is never a success, promotion then also requires avoidance.

We use vanilla A2C (Mnih et al., 2016): one actor gradient step per batch of fresh on-policy episodes, with no importance ratios, clipping or replay. For an episode of length $`T`$ with critic predictions $`\hat{V}(s_t)`$ and $`\hat{V}(s_T) = 0`$, let $`\delta_t = r_t + \gamma\hat{V}(s_{t+1}) - \hat{V}(s_t)`$. Advantages and critic targets are computed backward,

```math
\hat{A}_t = \sum_{l \ge 0} (\gamma\lambda)^l \delta_{t+l} = \delta_t + \gamma\lambda\hat{A}_{t+1}, \qquad y_t = \hat{A}_t + \hat{V}(s_t), \qquad\qquad (11)
```

with $`\delta_t = 0`$ for $`t \ge T`$.

Every $`E = 8`$ episodes, the $`N`$ collected transitions form one batch. The actor takes a single Adam step (Kingma & Ba, 2015) on

```math
\mathcal{L}_{\mathrm{actor}} = -\frac{1}{N}\sum_{i=1}^{N} \log\pi_\theta(a_i|s_i)\,\tilde{A}_i - c_{\mathrm{ent}}(k)\,\bar{H}_{\mathrm{thr}} + c_{\mathrm{KL}}(k)\,\bar{D}_{\mathrm{KL}}, \qquad\qquad (12)
```

```math
\mathcal{L}_{\mathrm{critic}} = \frac{1}{N}\sum_{i}\big(f_w(s_i) - \tilde{y}_i\big)^2
```

The critic minimises the squared error to normalised targets $`\tilde{y}_i`$ over 4 epochs of shuffled minibatches of 512 transitions.

## Five configurations, two studies

| Configuration | $`c_{\mathrm{prog}}`$ | $`\lambda`$ | Curriculum | Study 1 (10k eps, no NIFO) | Study 2 (15k eps + NIFO) |
|---|:-:|:-:|:-:|:-:|:-:|
| Sparse MC + curriculum | 0 | 1 | ✓ | ✓ | ✓ |
| Shaped GAE + curriculum | 2 | 0.95 | ✓ | ✓ | ✓ |
| Sparse MC, no curriculum | 0 | 1 | ✗ | ✓ | ✗ |
| Shaped GAE, no curriculum | 2 | 0.95 | ✗ | ✓ | ✗ |
| Shaped MC + curriculum | 2 | 1 | ✓ | ✓ | ✓ |

**24 runs** (3 seeds each) · **100 unseen test seeds** per run ⇒ **2,400 rollouts** · CPU, MuJoCo 3.12 / PyTorch 2.14

## Results

### Study 1 — nominal flight (no NIFO)

![Study 1 landing trajectories](docs/figures/landing_anim_NONIFO.gif)

*Figure 1. Top: drone paths in the first test episodes of each seed; dashed circles bound the spawn ring. Bottom: landing centroid of the 10 sensors in every test episode (filled: success; hollow: miss); the circle is the 1 m success radius and + the bullseye.*

All 15 runs solve the task (Table 2): 100.0 ± 0.0% test success, no forced releases or timeouts, and tight landing clusters centered on the bullseye at 0.20–0.21 m mean miss, well inside the 1 m success circle (Figure 1, bottom). Study 1 therefore measures learning speed and flight style rather than final accuracy.

*Table 2. Study 1 (no NIFOs): unseen test performance (100 episodes per seed, 3 seeds per configuration, best validation checkpoint). All 15 runs achieve 100% success with 0% forced releases, timeouts, and out-of-bounds exits; miss standard deviation is < 0.003 m. Return is $`R_{\mathrm{unsh}}`$; Ep. to 60% is the first validation reaching 60% success (all 3/3 seeds). Bold: best value.*

| Configuration | Return ↑ | Miss (m) ↓ | Ep. to 60% ↓ |
|---|:-:|:-:|:-:|
| Sparse MC + curr. | **−2.1 ± 0.0** | 0.21 | 1000 ± 500 |
| Shaped GAE + curr. | −2.1 ± 0.0 | **0.20** | **833 ± 289** |
| Sparse MC, no curr. | −2.1 ± 0.1 | 0.20 | 2167 ± 289 |
| Shaped GAE, no curr. | −2.2 ± 0.0 | 0.20 | 1500 ± 0 |
| Shaped MC + curr. | −2.1 ± 0.1 | 0.20 | **833 ± 289** |

<table>
<tr>
<td width="50%" align="center" valign="top"><img src="docs/figures/fig2_study1_curves_steps.png" width="420" alt="fig2_study1_curves_steps.png"></td>
<td width="50%" align="center" valign="top"><img src="docs/figures/fig3_study1_curves_episodes.png" width="420" alt="fig3_study1_curves_episodes.png"></td>
</tr>
<tr>
<td width="50%" valign="top"><em>Figure 2. Study 1 validation curves vs. environment steps (no NIFOs; 3-seed mean ±1 std, faint lines: individual seeds). Because seeds finish 10k episodes at different step counts, shorter seeds are carried forward at their final score (LOCF) up to the longest seed per configuration (2.31–3.85M steps). Dashed lines: 60% success and 1 m miss; stars: first mean-curve crossing.</em></td>
<td width="50%" valign="top"><em>Figure 3. Study 1 validation curves vs. training episodes (no NIFOs; 3-seed mean ±1 std on 50 held-out full-ring episodes). Dashed lines and stars as in Figure 2.</em></td>
</tr>
</table>

### Study 2 — moving interceptor

![Study 2 landing trajectories](docs/figures/landing_anim_YESNIFO.gif)

*Figure 4. Top: drone paths in the first test episodes of each seed; dashed circles bound the spawn ring. Bottom: landing centroid of the 10 sensors in every test episode (filled: success; hollow: miss; crosses: NIFO collisions); the circle is the 1 m success radius and + the bullseye.*

*Table 1. Study 2 (one intercepting bouncing NIFO at 1.5 m s⁻¹, enabled from curriculum stage 3): test performance on 100 unseen episodes per training seedMean ± std across 3 seeds of unshaped return $`R_{\mathrm{unsh}}`$, miss distance, success, NIFO collision, forced-release, and timeout rates, plus validation episodes to 60% success (seeds reaching threshold in parentheses).*

| Configuration | Seeds | Return ↑ | Miss (m) ↓ | Success (%) ↑ | Collision (%) ↓ | Forced (%) ↓ | Timeout (%) ↓ | Ep. to 60% ↓ |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Sparse MC + curriculum | 3 | **−17.2 ± 3.4** | **1.23 ± 0.10** | **74.3 ± 4.9** | 14.0 ± 9.8 | **0.0 ± 0.0** | **0.0 ± 0.0** | **10500 ± 2179 (3/3)** |
| Shaped GAE + curriculum | 3 | −20.9 ± 13.6 | 1.64 ± 1.33 | 58.3 ± 30.9 | **4.7 ± 3.8** | 4.7 ± 4.2 | 4.7 ± 4.2 | 14250 ± 354 (2/3) |
| Shaped MC + curriculum | 3 | −25.9 ± 9.6 | 2.05 ± 1.11 | 43.7 ± 18.9 | 15.3 ± 5.1 | 11.3 ± 9.3 | 11.3 ± 9.3 | 9750 ± 354 (2/3) |

**Sparse MC + curriculum is the most reliable.** It ranks first on unshaped return (−17.2 ± 3.4), miss (1.23 ± 0.10 m) and success (74.3 ± 4.9%), never times out, and is the only configuration whose three seeds all reach 60% validation success (10,500 ± 2,179 episodes, 1.95M ± 0.81M steps) and complete the curriculum.

**Shaped GAE + curriculum** collides about 3× less (4.7 ± 3.8%, versus 14.0% and 15.3%) and trains on roughly 2.8× fewer environment steps (0.88–1.42 M versus 2.56–3.87 M for Sparse MC over 15,000 episodes; Figure 5). It produced the best single run (seed 2: 86% success, 0.54 m miss, return −7.77), but it is bimodal across seeds (58.3 ± 30.9% success; 2/3 seeds reach 60%, after 14,250 ± 354 episodes and 1.10M ± 0.04M steps).

**Shaped MC + curriculum** is worst overall: return −25.9 ± 9.6, miss 2.05 ± 1.11 m, success 43.7 ± 18.9%, the most collisions (15.3 ± 5.1%) and the most timeouts (11.3 ± 9.3%), in which the drone hovers without releasing; it is also the least step-efficient (3.29–4.19 M steps).

<table>
<tr>
<td width="50%" align="center" valign="top"><img src="docs/figures/fig5_study2_curves_steps.png" width="420" alt="fig5_study2_curves_steps.png"></td>
<td width="50%" align="center" valign="top"><img src="docs/figures/fig6_study2_curves_episodes.png" width="420" alt="fig6_study2_curves_episodes.png"></td>
</tr>
<tr>
<td width="50%" valign="top"><em>Figure 5. Study 2 validation curves vs. environment steps (with NIFO; conventions and LOCF as in Figure 2). Faint per-seed traces show Shaped GAE's bimodal split (0.88–1.42M steps) against Sparse MC (2.56–3.87M) and Shaped MC (3.29–4.19M).</em></td>
<td width="50%" valign="top"><em>Figure 6. Study 2 validation curves vs. training episodes (with NIFO; 3-seed mean ±1 std; conventions as in Figure 3).</em></td>
</tr>
</table>

## Takeaways

![Takeaways](docs/figures/slide11_takeaways.png)

## Conclusions

Shaping gains measured in unobstructed flight did not transfer to dynamic obstacle avoidance. The dense progress reward $`+c_{\mathrm{prog}}(\rho_t - \rho_{t+1})`$ helped when the best path was a straight line to the bullseye (Study 1), but once a moving NIFO required sideways avoidance (Study 2), adding it under the same Monte Carlo estimator coincided with a drop in success from 74.3% to 43.7%.

GAE with λ = 0.95 was a high-leverage, high-variance choice. Paired with shaping, it gave the most step-efficient training in both studies (1.5–1.6× fewer environment steps without NIFOs, about 2.8× fewer with them) and the safest avoidance (4.7% collisions), but one of three seeds fell into a premature-release trap, widening the across-seed spread of success to ±30.9 points.

For safety-critical delivery with a delayed terminal reward, undiscounted sparse Monte Carlo A2C with a spawn curriculum was the strongest default we tested. Without any dense navigation reward, it reached 100% test success in free airspace and, under a moving interceptor, the highest mean accuracy (74.3 ± 4.9% success, 1.23 ± 0.10 m miss), with no forced releases or timeouts and full curriculum completion on all three seeds. More seeds, a sparse GAE configuration that separates the two factors, and obstacle-aware potentials that do not penalise detours are natural next steps.

## Repository contents and usage

| Path | Contents |
|---|---|
| `dandelion_a2cPLANAR.py` | Environment, A2C learner, curriculum and experiment launcher |
| `eval_and_plot4.py` | Post-training test evaluation and figures |
| `skydioX2.xml`, `dandelion-3D.xml`, `nifo.xml`, `asset/` | MuJoCo models and meshes |
| `runs/study1_planar_no_nifoGOOD/` | Study 1 runs, checkpoints, test results and figures |
| `runs/study2_planar_with_nifoGOOD/` | Study 2 runs, checkpoints, test results and figures |
| `docs/` | Paper, slides and the figures used in this README |

Software: MuJoCo 3.12.0, PyTorch 2.14.0+cu130 and NumPy 2.2.6, on CPU.

From the repository folder, evaluate the pretrained models on the unseen test seeds, or only regenerate the plots:

```bash
python eval_and_plot4.py --out-dir runs/study1_planar_no_nifoGOOD
python eval_and_plot4.py --out-dir runs/study2_planar_with_nifoGOOD

python eval_and_plot4.py --out-dir runs/study1_planar_no_nifoGOOD --plots-only
python eval_and_plot4.py --out-dir runs/study2_planar_with_nifoGOOD --plots-only
```

## References

Iyer, V., Gaensbauer, H., Daniel, T. L., and Gollakota, S. Wind dispersal of battery-free wireless devices. *Nature*, 603(7901):427–433, 2022. doi: 10.1038/s41586-021-04363-9.

Kingma, D. P. and Ba, J. Adam: A method for stochastic optimization. In *International Conference on Learning Representations*, 2015. arXiv:1412.6980.

Mnih, V., Badia, A. P., Mirza, M., Graves, A., Lillicrap, T., Harley, T., Silver, D., and Kavukcuoglu, K. Asynchronous methods for deep reinforcement learning. In *Proceedings of the 33rd International Conference on Machine Learning*, volume 48 of *Proceedings of Machine Learning Research*, pp. 1928–1937. PMLR, 2016.

Ng, A. Y., Harada, D., and Russell, S. J. Policy invariance under reward transformations: Theory and application to reward shaping. In *Proceedings of the Sixteenth International Conference on Machine Learning*, pp. 278–287. Morgan Kaufmann, 1999.

Todorov, E., Erez, T., and Tassa, Y. MuJoCo: A physics engine for model-based control. In *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, pp. 5026–5033, 2012.

The complete reference list is in the [paper](docs/ME561_Final_Project2.pdf).
