# Game Systems Technical Design Document: Composite Potential Fields (CPF) Guard AI

**Source paper:** Kaijie Xu and Clark Verbrugge, *Generic Guard AI in Stealth Game with Composite Potential Fields*, Department of Computer Science, McGill University. arXiv:2508.18527v1 [cs.AI], 25 Aug 2025.

**How to read this document.** Most content restates the paper. Two kinds of callout mark content that does **not** come from the paper:

> **Design interpretation:** a value, label or claim this document derives or adds. It is not stated in the paper.

> **Implementation note:** a gap, ambiguity or inconsistency in the paper, with the fix this document recommends.

---

## 1. System Overview & Core Design Philosophy

Patrolling guard behavior is central to immersion, perceived challenge and strategic depth in stealth games. Most shipped systems rely on hand-scripted routes or simple state-machine routines. These are costly to maintain, highly repetitive, easily memorized and hard to adapt to new environments. When guards always fall for the same distractions or never vary their routes, expert players feel they are exploiting a script rather than outsmarting an adversary.

Prior work addresses parts of this problem, each with trade-offs:

- **Probabilistic models** track likely player positions, for example occupancy maps (Isla 2006, 2013), opponent-position prediction (Hladký & Bulitko 2008) and skeleton-based multi-agent search (Al Enezi & Verbrugge 2021). They can be computationally heavy or overly specialized.
- **Dynamic coverage** sends guards toward under-patrolled areas, for example the "staleness" metric (Al Enezi & Verbrugge 2020, 2023a). It sacrifices pursuit efficiency.
- **Reinforcement learning** coordinates complex behaviors such as ambushes (Chia 2022). Its policies are opaque, computationally expensive and hard to retune.

This document specifies **Composite Potential Fields (CPF)**, a generic, fully explainable, training-free guard decision framework. It derives from Artificial Potential Fields in robotics (Khatib 1986). CPF combines three interpretable maps into one kernel-filtered decision criterion: an **Information Field**, a **Confidence Field** and a **Connectivity Field**. A handful of decay and weight parameters let guards blend patrol, search and pursuit without an explicit state machine, scripted paths or retraining. The same method runs on both occupancy grids and NavMesh partition graphs.

The paper lists four key contributions:

1. A generic, explainable guard AI based on composite potential fields that integrates global and local information.
2. A kernel-filtered decision process that balances exploration and pursuit without training.
3. Experimental analysis showing better performance across diverse scenarios.
4. Straightforward extensions that bring common stealth mechanics into the same unified framework.

### 1.1 Architecture comparison

> **Design interpretation:** the paper contains no table like this one. Cells marked *(paper)* are backed by the paper's results. All other cells are this document's qualitative assessment. The paper did not evaluate RL.

| Dimension | Hand-crafted waypoints | Finite State Machine | Staleness-based FSM | Reinforcement learning | CPF |
|---|---|---|---|---|---|
| Authoring burden | High: routes authored per level | Moderate: transition conditions need tuning | Low: node scores update automatically | Very high: needs training environments | Low: graph auto-generated from navigation geometry. Parameters still need manual tuning (the paper tuned them by hand). |
| Route predictability | Fixed and easily memorized | High for production FSMs with fixed loops. The paper's FSM baseline patrols *random* paths. | Low: drives coverage of unvisited zones | Variable | Low: no fixed routes |
| Movement naturalness | High along preset paths, poor when interrupted | Abrupt state switches. High backtracking in the paper (53.34 on grid, 64.22 on NavMesh). | Grid: moderate backtracking (9.14). NavMesh: severe "vacuum-cleaner" back-and-forth (165.86). *(paper)* | Often erratic | Lowest backtracking of all realistic baselines (2.94 on grid, 16.69 on NavMesh). *(paper)* |
| Pursuit efficiency | Brittle outside scripted zones | Weak: 0.12–0.27 capture rate *(paper)* | Grid: moderate (0.56). NavMesh: strong (0.91–0.95). *(paper)* | Potentially high | Strong: 0.80 on grid, 0.82–0.93 on NavMesh *(paper)* |
| Explainability | High | High | High | Opaque policy network | High: every node holds inspectable scalar values |

---

## 2. Spatial Representation & Environmental Substrates

CPF runs on two navigation representations: a lightweight discrete grid for prototyping, and a NavMesh partition graph for production engines.

### 2.1 Occupancy grid abstraction

The level is discretized into an $r \times c$ array of square cells $c_{ij}$. Walkable cells are encoded as `0` and non-walkable cells as `1`. Player and guards each occupy exactly one cell at a time.

At each decision tick an agent may move to one of its four orthogonal neighbors (up, down, left, right), if that cell is walkable. Its position then snaps to the center of the target cell.

Distances $d(\cdot,\cdot)$ are **grid distances**, meaning shortest-path steps over walkable cells computed by BFS. Because walls block paths, these can be longer than raw Manhattan distance. Manhattan distance appears in the paper only as the thrown-decoy range limit (§6).

### 2.2 NavMesh partition graph abstraction

The paper builds a graph $G = (V, E)$ from Unity's NavMesh triangulation:

- Each triangle's **centroid** is a node $v \in V$.
- An edge $(u, v) \in E$ connects two triangles that share a mesh edge.
- Player and guards are standard `NavMeshAgent` components. When a guard selects a target node, Unity's pathfinder moves it continuously along the mesh until it reaches the centroid.

This separates high-level decisions from low-level steering and obstacle avoidance, and gives smooth, obstacle-aware movement.

> **Implementation note:** edge length and distance on the partition graph are not specified. Use centroid-to-centroid Euclidean distance as the edge weight for path-length thresholds such as $R_{\text{edge}}$ (§5.1). Hop count suits the field propagations, which the paper performs by BFS.

---

## 3. The Tri-Field Mathematical Engine

Three complementary fields each serve one objective: pursuit (Information), coverage (Confidence) and topological preference (Connectivity). Guards **minimize** potential, so negative values attract and positive values repel.

### 3.1 Information Field $I(n)$: the player's "scent"

**Temporal decay.** At every update, existing values decay:

$$I(n) \leftarrow \rho \cdot I(n)$$

where $\rho \in (0,1)$ is the temporal decay rate, shared with the Confidence Field (default $\rho = 0.95$).

**Event-driven reset.** When any guard **first detects** the player at node $p_t$, $I(n)$ is reset to 0 for all nodes. A negative (attractive) potential is then propagated from $p_t$ by BFS:

$$I(n) = -I_0 \cdot \gamma_I^{\,d(p_t, n)}, \quad \forall n \in V$$

- $I_0 > 0$ is the initial attraction magnitude (default $5.0$).
- $\gamma_I \in (0,1)$ is the spatial decay factor (default $0.9$).
- $d(p_t, n)$ is the grid or graph distance from $p_t$ to $n$.

If the player is not seen again, the well flattens through temporal decay and outdated clues lose relevance.

> **Implementation note:** the paper says "first detects" and does not say whether to re-seed every tick while the player stays visible. **Recommended:** re-seed from the player's current node on every tick where any guard sees the player, so the well tracks a moving target. Then let temporal decay run once contact is lost. This matches the weight schedule, which also snaps to its maximum on every tick with detection (§4.1).

### 3.2 Confidence Field $C(n)$: patrol coverage

$C(n)$ measures how well each area is or recently was covered by guards. First, existing values decay at rate $\rho$. Then each guard at position $g_t$ adds positive potential that decays with distance from the guard:

$$C(n) \leftarrow \rho \cdot C(n) + \sum_{g \in \text{Guards}} C_0 \cdot \gamma_C^{\,d(g_t, n)}$$

- $C_0 > 0$ is the per-guard injection magnitude, i.e. the boost one guard deposits at its own node (default $1.0$).
- $\gamma_C \in (0,1)$ is the spatial decay factor for confidence (default $0.8$).

Recently patrolled areas become repulsive hills. This discourages immediate revisits and promotes patrol diversity, and the shared field also pushes guards apart from one another.

> **Implementation note:** the paper says the injection reaches the guard's "neighbor nodes", decaying with distance, but gives no cut-off radius. An unbounded BFS per guard per tick works on the paper's map sizes (≤ 437 nodes). On larger maps, cap the injection where $C_0 \gamma_C^{d}$ falls below a small epsilon.

### 3.3 Connectivity Field $N(n)$: static topology

$N(n)$ is computed once from the map topology:

$$N(n) = \kappa - |\text{Nbr}(n)|$$

$\text{Nbr}(n)$ is the set of neighbors of $n$, and $\kappa$ is a constant, typically the maximum degree in the graph (or 4 on a 4-connected grid). Dead-ends and narrow corridors have fewer neighbors, so they get **higher** $N(n)$.

Per the paper, guards prioritize or deprioritize these features "based on the sign and magnitude of their weights".

> **Implementation note:** with the default $w_N = +0.1$ and guards minimizing potential, dead-ends are **mildly avoided**. To make guards favor dead-ends, flip the field instead of the weight, e.g. $N'(n) = |\text{Nbr}(n)| - \kappa$. A negative weight would break the proportional weight split in §4.1, which assumes positive base weights.

### 3.4 Field visualization (paper Figure 1)

The paper's Figure 1 shows each field on its test maze, with the player as a red dot and three guards as blue dots with vision radii:

- **Information:** a cool-colored (attractive) well that fades with distance from the player's current or last known position.
- **Confidence:** warm-colored (high) regions around guards and their recent paths.
- **Connectivity:** distinct patches at bottlenecks and dead-ends.

> **Design interpretation:** per-field heatmap overlays like these make a cheap and valuable in-engine debug view.

---

## 4. Dynamic Weight Scheduling & FSM-Free Transitions

At each decision point, a guard evaluates the composite potential:

$$P(n) = w_I(t)\, I(n) + w_C(t)\, C(n) + w_N(t)\, N(n)$$

The guard's behavior shifts between pursuit, area patrol and exploration of topological features as the weights change. There are no explicit Patrol, Chase or Search states.

### 4.1 Weight schedule

The weights are updated globally each frame:

$$
w_I(t) =
\begin{cases}
w_I^{\max}, & \text{if player detected} \\
\max\!\left(w_I^{\text{base}},\; w_I(t-1) - \delta_w \Delta t\right), & \text{otherwise}
\end{cases}
$$

The remaining budget $1 - w_I(t)$ is split between $w_C$ and $w_N$ in their base ratio, so the three weights sum to 1:

$$w_C(t) = \big(1 - w_I(t)\big)\frac{w_C^{\text{base}}}{w_C^{\text{base}} + w_N^{\text{base}}}, \qquad
w_N(t) = \big(1 - w_I(t)\big)\frac{w_N^{\text{base}}}{w_C^{\text{base}} + w_N^{\text{base}}}$$

The defaults are $w_I^{\text{base}} = 0.4$, $w_C^{\text{base}} = 0.5$, $w_N^{\text{base}} = 0.1$, $w_I^{\max} = 0.9$, $\delta_w = 0.05$ and $\Delta t = 1\,\text{s}$. The paper names the last two base weights $w_C^{\text{patrol}}$ and $w_N^{\text{patrol}}$.

### 4.2 Behavioral phases

> **Design interpretation:** the paper gives only the schedule above. The phase names, the pursuit-phase values of $w_C$ and $w_N$, and the 10 s duration below are derived from it. They are not stated in the paper.

| Phase | Trigger | $w_I$ | $w_C$ | $w_N$ | Expected behavior |
|---|---|---|---|---|---|
| Patrol | No detection; $w_I$ back at base | 0.40 | 0.50 | 0.10 | Confidence repulsion spreads guards across the map |
| Pursuit | Player detected this tick | 0.90 | 0.083 | 0.017 | The Information well dominates; guards converge on the sighting |
| Transition | Contact lost | 0.90 → 0.40 over **10 s** ($0.5 / 0.05$) | 0.083 → 0.50 | 0.017 → 0.10 | The well flattens while confidence repulsion returns |

---

## 5. Kernel-Filtered Decision Making

Raw potentials on a discrete graph can contain narrow, localized spikes. CPF scores candidate moves with a smoothed potential rather than raw $P$.

> **Note:** the paper discusses local minima only as a known weakness of potential fields in general. It mentions heuristic, stochastic and memory-based fixes from the literature. It does **not** claim the kernel solves local minima; it presents the kernel as a noise filter. Whether guards can stall in local minima is not evaluated.

### 5.1 Candidate set $C(n_t)$

> The paper reuses the letter $C$ here for the candidate set. It is unrelated to the Confidence Field $C(n)$.

- **Grid:** the four orthogonal neighbor cells, giving one-step moves.
- **Partition graph:** a BFS from the current node $n_t$ that expands until the accumulated path length reaches a lookahead threshold $R_{\text{edge}}$. The paper sets this to roughly **2–3× the average inter-node (centroid-to-centroid) distance**, tuned empirically to balance foresight against computational cost. The nodes reached at the threshold are the candidates. If the search finds no viable candidates within $R_{\text{edge}}$, for example in confined spaces or at the boundary of the explorable area, the set falls back to the directly adjacent nodes.

### 5.2 Kernel smoothing

Each candidate $x$ is scored by a distance-weighted average of $P$ over its neighborhood:

$$K(x) = \frac{\sum_{y \in R_\delta(x)} \lambda^{d(x,y)}\, P(y)}{\sum_{y \in R_\delta(x)} \lambda^{d(x,y)}}$$

- $R_\delta(x) = \{\, y \mid d(x,y) \le \delta \,\}$ is the local neighborhood (default $\delta = 3$).
- $\lambda \in (0,1)$ controls spatial decay (default $0.8$).

This suppresses high-frequency spikes while keeping broad, low-frequency gradients. The guard picks:

$$n_{t+1} = \arg\min_{x \in C(n_t)} K(x)$$

The chosen centroid or cell is sent to the agent's pathfinder. Minimizing $K$ pulls guards toward strong attractive signals, such as the Information well, while weighing repulsive fields like recent Confidence, and topological preferences.

> **Implementation note:** tie-breaking between candidates with equal $K$ is unspecified. Use a deterministic rule, or a seeded random one, so runs are reproducible.

---

## 6. Modular Stealth Mechanics

The paper implemented seven common stealth mechanics as extensions to the Information and Confidence fields.

> **Validation status:** these were **only briefly validated through hand-guided simulations**. There were no large-scale automated tests and no evaluation with human players. The behaviors below are plausibility observations, not benchmarked results.

| Mechanic | Field | Rule (paper's values) | Persistence | Observed behavior (hand-guided) |
|---|---|---|---|---|
| Footstep noise | Temporary information $I_{\text{temp}}$ (kept alongside the global $I$) | When the player sprints at $x_s$: $I_{\text{temp}}(y) \mathrel{+}= A_n \alpha^{d(x_s,y)}$, with $A_n = 3.0$, $\alpha = 0.6$, $d \le 5$ | Every second, $I_{\text{temp}} \leftarrow 0.8\, I_{\text{temp}}$ | Guards briefly veer toward the sprint path, then resume patrol once $I_{\text{temp}} < 0.1$ |
| Thrown decoy | $I_{\text{temp}}$ | A one-off impulse identical to footstep noise at landing point $x_t$. 10 s player cooldown. Placement within a Manhattan radius of 4 cells, avoiding walls. | Same decay as footsteps | Guards reliably investigate the landing spot before returning to patrol |
| Static decoy | Persistent map $I_{\text{static}}$ | Precomputed over the whole grid or graph at game start: $I_{\text{static}}(y) = A_d \beta^{d(x_d,y)}$, with $A_d = 5.0$, $\beta = 0.8$. When the player activates it at $x_d$, $I_{\text{static}}$ is added into the global $I$ using a full-map BFS. | Removed after the first guard arrives and "disarms" it for 3 s | Guards converge, then return to baseline patrol |
| Corpse discovery | Persistent map $I_{\text{corpse}}$ | When a guard is killed at $x_c$: $I_{\text{corpse}}(y) = A_c\, \tau_c^{\,t}\, \sigma_c^{\,d(x_c,y)}$, with $A_c = 4.0$, $\tau_c = 0.95/\text{s}$, $\sigma_c = 0.7$ | Removed only after a guard reaches $x_c$ and inspects for 10 s | Crowding around the body, then gradual dispersal |
| Lighting | Confidence $C$ | In tagged dark cells, temporal decay is $0.80$ instead of the global $0.95$ | Continuous | Guards revisit shadowed areas more often, like a cautious search |
| Rain | $I_{\text{temp}}$ (footsteps) | Footstep amplitude halved ($A_n = 1.5$); decay parameter increased ($\alpha = 0.7$) | While raining | Guards detected only very close footsteps |
| Concealment (grass, smoke) | Confidence and guard vision | Cells tagged "concealing" use the lighting decay rate ($0.80$) and reduce each guard's view range $r$ to $0.7r$ | While active | Guards paused at smoke boundaries and hesitated before entering tall grass |

> **Implementation note (signs):** the paper writes all four injections with **positive** amplitudes. Because guards minimize potential, positive values *repel* guards, which is the opposite of the described behavior. It also says $I_{\text{static}}$ is added into $I$, which is negative by convention. **Recommended:** inject $-A \cdot (\text{decay})^{d}$, matching the sign of $I(n)$.

> **Implementation note (combining $I_{\text{temp}}$):** the paper keeps $I_{\text{temp}}$ "in addition to" the global $I$ but never says how it enters $P(n)$. **Recommended:** use $I_{\text{total}}(n) = I(n) + I_{\text{temp}}(n) + I_{\text{corpse}}(n)$ in place of $I(n)$ in §4, weighted by $w_I(t)$. Note that $I_{\text{static}}$ is merged directly into $I$ when the decoy is activated.

> **Implementation note (symbols):** the paper writes the corpse formula as $A_c \gamma^t \delta^{d}$. Those letters collide with $\gamma_I$, $\gamma_C$ and the kernel radius $\delta = 3$, so this document renames them $\tau_c$ (temporal) and $\sigma_c$ (spatial). The text doesn't define $t$; read it as seconds since the kill.

> **Implementation note (lighting):** the paper calls 0.95 the "global Confidence-decay". That value equals the temporal rate $\rho$, not the spatial $\gamma_C = 0.8$, so this document reads the override as replacing $\rho$ in dark cells.

> **Implementation note (rain):** under the paper's formula, raising $\alpha$ from 0.6 to 0.7 makes footstep influence fall off *more slowly* with distance. The observed result ("detected only very close footsteps") presumably comes from the halved amplitude, given the $< 0.1$ cut-off. Check this in playtests.

---

## 7. Benchmark Evaluation

### 7.1 Test levels (paper Table 1)

Each layout is approximated by a binary 0/1 grid for the Grid environment, or baked into a NavMesh triangulation for the Partition environment.

| Level | Source | Triangles | Min area | Max area | Avg area | Grid (rows × cols) | Walkable | Non-walkable |
|---|---|---|---|---|---|---|---|---|
| Arkham | *Batman: Arkham Asylum*, Medical Facility | 140 | 0.1111 | 20.5000 | 2.8789 | 28 × 26 | 548 (75%) | 180 (25%) |
| Dishonored | *Dishonored 2*, Grand Palace | 238 | 0.0833 | 15.3472 | 2.0090 | 26 × 39 | 726 (72%) | 288 (28%) |
| Miami | *Hitman 2*, Miami | 178 | 0.0417 | 9.2083 | 1.1891 | 26 × 21 | 377 (69%) | 169 (31%) |
| Test (Maze) | Handcrafted maze | 357 | 0.0025 | 6.9525 | 0.2220 | 20 × 20 | 206 (52%) | 194 (48%) |
| TLOU | *The Last of Us Part II*, Seattle Bridge | 437 | 0.0017 | 2.5359 | 0.3008 | 14 × 30 | 255 (61%) | 165 (39%) |

Areas are in world units². These levels vary along three axes:

- **Scale:** from the compact TLOU grid to the larger Dishonored map.
- **NavMesh granularity:** Test and TLOU have dense meshes of many small triangles; Arkham has sparser, larger triangles.
- **Spatial density:** Test is close to a 50/50 walkable split; Arkham and Dishonored are 72–75% walkable.

### 7.2 Guard control modes

The internal logic of commercial guards is closed-source, so the paper approximates them with simplified baselines:

- **Potential Field (PF):** the CPF method in this document.
- **Random Walk:** picks a random reachable neighbor at each decision tick, ignoring history and the player.
- **Finite State Machine (FSM):** switches between Patrol (random paths), Investigate, Chase and Return, using these parameters:
  - Info threshold = 1
  - $T_{\text{Investigate}}$ = 3 s
  - $T_{\text{LoseSight}}$ = 2 s
  - Chase max = 10 s
  - Return max = 5 s
  - Decision interval = 1 s
- **Staleness-based FSM:** each node keeps a staleness value (time since last patrol, increment = 1). Patrol goes to the stalest nodes, with the usual Investigate and Chase transitions.
- **Cheat:** follows the shortest path to the player's true position. This is an idealized upper bound.

### 7.3 Player policies

- **MaxMin:** simulates moves several steps ahead and picks the one that maximizes the minimum distance to any guard along the path.
- **SafetyGraph:** computes shortest-path distances from every guard to every node (guard arrival time $T_g$) and from the player to every node ($T_p$). Node safety is $S = T_g - T_p$. The player plans with A*, penalizing paths through nodes with low safety margins.

### 7.4 Scenarios and protocol

- **Capture experiment** (short-term pursuit under higher difficulty): player speed is 120% of base and guard view range is 80% of base. The player has 3 HP and **loses 1 HP per second for each guard whose attack range covers the player**, so damage stacks with multiple guards. A trial ends when HP reaches 0 (capture) or after 60 s.
- **Fixed-time experiment** (long-term patrol stability): 100% speed and 100% view range. Each trial runs exactly 60 s regardless of player health or captures.
- **Initialization:** the player starts at the node or cell that maximizes its minimum shortest-path distance to any guard, outside every guard's initial line of sight.
- **Repeats:** $R = 50$ with independent seeds for every (environment, guard mode, player policy, level) combination: 2 × 5 × 2 × 5.
- **AI update interval:** 1 s.
- **Outputs:** per-trial metrics, plus Visit and Attack heatmaps exported as CSV.

> **Implementation note:** the paper does not say how play continues after a capture in the fixed-time run, for example whether the player respawns or HP resets. CapturesInTime depends on this.

### 7.5 Metrics

| Metric | Experiment | Definition | Better |
|---|---|---|---|
| CaptureRate | Capture | Proportion of trials that end in a capture | Higher |
| CaptureTime | Capture | Time to capture, in successful trials | Lower |
| CapturesInTime | Fixed-time | Total player captures in 60 s | Higher |
| CoverageRate | Fixed-time | Share of unique map areas visited by guards | Higher |
| AvgGuard-PlayerDist | Fixed-time | Average distance between the player and the **closest** guard (m) | Lower = closer pursuit |
| FirstDetectTime | Fixed-time | Time until the player is first detected (s) | Lower |
| BacktrackCount | Fixed-time | How often guards immediately revisit recent locations (within the last **N = 5** steps) | Lower = more natural |

> **Implementation note:** NavMesh CoverageRate values exceed 1.0 (up to 1.73), which cannot be a true proportion. The paper doesn't explain this. Compare coverage only within the same environment, never between Grid and Partition.

### 7.6 Results (paper Table 3, mean ± std over all five levels)

**Grid environment**

| Guard | Player | CaptureRate | CaptureTime (s) | CapturesInTime | Coverage | AvgDist (m) | FirstDetect (s) | Backtracks |
|---|---|---|---|---|---|---|---|---|
| Cheat | MaxMin | 0.95 | 20.25 ± 14.66 | 20.85 ± 25.51 | 0.76 ± 0.16 | 8.26 ± 2.99 | 11.46 ± 9.97 | 15.60 ± 29.36 |
| Cheat | SafetyGraph | 0.95 | 20.23 ± 14.68 | 20.84 ± 25.52 | 0.75 ± 0.16 | 8.27 ± 2.99 | 11.36 ± 9.96 | 15.60 ± 29.36 |
| FSM | MaxMin | 0.12 | 55.10 ± 14.68 | 3.23 ± 12.37 | 0.61 ± 0.15 | 17.80 ± 5.86 | 47.46 ± 22.71 | 53.34 ± 14.19 |
| FSM | SafetyGraph | 0.15 | 53.60 ± 16.08 | 2.38 ± 10.08 | 0.61 ± 0.14 | 18.29 ± 5.96 | 45.03 ± 23.97 | 54.65 ± 14.16 |
| **PF** | MaxMin | 0.80 | 31.70 ± 19.72 | 4.18 ± 5.24 | 0.94 ± 0.10 | 15.17 ± 5.26 | 15.16 ± 15.07 | **2.94 ± 3.06** |
| **PF** | SafetyGraph | 0.80 | 31.39 ± 19.78 | 4.19 ± 5.22 | 0.94 ± 0.10 | 15.18 ± 5.25 | 15.10 ± 15.06 | **2.94 ± 3.06** |
| RandomWalk | MaxMin | 0.04 | 58.18 ± 9.48 | 0.20 ± 0.96 | 0.61 ± 0.14 | 17.90 ± 5.80 | 46.18 ± 23.18 | 56.48 ± 12.96 |
| RandomWalk | SafetyGraph | 0.08 | 56.92 ± 11.72 | 0.19 ± 0.94 | 0.62 ± 0.15 | 18.23 ± 5.96 | 45.45 ± 23.19 | 55.45 ± 13.15 |
| Staleness | MaxMin | 0.56 | 42.65 ± 18.90 | 5.45 ± 12.69 | 0.94 ± 0.08 | 15.74 ± 4.30 | 17.29 ± 17.02 | 9.14 ± 13.67 |
| Staleness | SafetyGraph | 0.62 | 40.51 ± 20.08 | 6.18 ± 13.67 | 0.94 ± 0.08 | 15.72 ± 4.53 | 15.35 ± 16.26 | 9.48 ± 13.49 |

**Partition (NavMesh) environment**

| Guard | Player | CaptureRate | CaptureTime (s) | CapturesInTime | Coverage | AvgDist (m) | FirstDetect (s) | Backtracks |
|---|---|---|---|---|---|---|---|---|
| Cheat | MaxMin | 1.00 | 10.61 ± 6.00 | 78.81 ± 48.61 | 1.21 ± 0.23 | 3.30 ± 1.09 | 4.18 ± 3.13 | 44.20 ± 48.64 |
| Cheat | SafetyGraph | 0.98 | 12.33 ± 9.53 | 116.76 ± 51.15 | 1.18 ± 0.20 | 3.00 ± 1.43 | 4.88 ± 4.00 | 97.29 ± 49.90 |
| FSM | MaxMin | 0.22 | 50.45 ± 19.46 | 10.77 ± 25.12 | 0.99 ± 0.27 | 14.85 ± 5.05 | 44.86 ± 23.69 | 64.22 ± 29.66 |
| FSM | SafetyGraph | 0.27 | 49.17 ± 20.13 | 12.07 ± 29.66 | 0.98 ± 0.26 | 14.31 ± 5.16 | 46.39 ± 23.49 | 61.72 ± 30.65 |
| **PF** | MaxMin | 0.93 | 21.10 ± 14.99 | 32.79 ± 22.97 | 1.72 ± 0.23 | 9.02 ± 4.76 | 9.95 ± 15.04 | **16.69 ± 13.89** |
| **PF** | SafetyGraph | 0.82 | 27.21 ± 19.36 | 28.78 ± 22.19 | 1.73 ± 0.21 | 9.62 ± 3.90 | 9.43 ± 13.58 | **19.43 ± 15.11** |
| RandomWalk | MaxMin | 0.03 | 59.17 ± 5.54 | 0.42 ± 2.10 | 0.99 ± 0.26 | 15.12 ± 4.75 | 45.86 ± 23.44 | 76.60 ± 15.07 |
| RandomWalk | SafetyGraph | 0.02 | 59.16 ± 6.59 | 0.72 ± 3.76 | 0.99 ± 0.24 | 14.47 ± 4.77 | 46.20 ± 22.96 | 75.54 ± 14.17 |
| Staleness | MaxMin | 0.91 | 21.72 ± 16.15 | 52.17 ± 38.85 | 1.72 ± 0.22 | 8.58 ± 3.78 | 9.35 ± 9.26 | 165.86 ± 25.95 |
| Staleness | SafetyGraph | 0.95 | 17.90 ± 14.24 | 78.08 ± 45.30 | 1.61 ± 0.23 | 8.14 ± 4.37 | 9.77 ± 9.55 | 165.86 ± 25.95 |

The paper's discussion centers on **MaxMin**, because its "maximize distance" rule gives stable, interpretable behavior. SafetyGraph sometimes stalls in dense partition meshes: many near-equal shortest paths force repeated tie-breaking, and the Euclidean A* heuristic gives little guidance, so expansions run long. The paper reports the SafetyGraph results without analyzing them.

### 7.7 Findings

**Where PF is strong**

- **Capture, Grid:** PF reaches a 0.80 rate at 31.7 s, against FSM (0.12, 55.1 s), RandomWalk (0.04, 58.2 s) and Staleness (0.56, 42.7 s). The paper says PF "closes over half" the gap between the classical baselines and Cheat (0.95, 20.3 s).
- **Capture, Partition (MaxMin):** PF reaches 0.93 at 21.1 s, beating FSM (0.22, 50.5 s) and RandomWalk, and roughly level with Staleness (0.91, 21.7 s). Cheat sets the bound at 1.00 and 10.6 s, so PF takes about twice Cheat's time.
- **Naturalness:** PF has the lowest backtracking of the realistic baselines in both environments. Grid: 2.94 vs Staleness 9.14 and FSM 53.34. Partition: 16.69 vs Staleness 165.86, which the paper calls an unnatural "vacuum-cleaner" revisit pattern.
- **Coverage:** PF ties Staleness on coverage (Grid 0.94 vs 0.94; Partition 1.72 vs 1.72). The paper reports PF's grid coverage more precisely as 0.945 ± 0.097.

**Where PF is not the best**

- **CapturesInTime:** Staleness beats PF in both environments (Grid 5.45 vs 4.18; Partition 52.17 vs 32.79). The paper explains that PF's "encircle-and-squeeze" pattern produces fast first captures but avoids over-concentrating guards.
- **SafetyGraph player, Partition:** Staleness outperforms PF on capture rate (0.95 vs 0.82) and capture time (17.90 s vs 27.21 s).
- **AvgDist and FirstDetect, Partition:** PF is slightly worse than Staleness (9.02 vs 8.58 m; 9.95 vs 9.35 s). The paper's text says PF "slightly outperforms" Staleness on these metrics. That holds on Grid only (15.17 vs 15.74 m; 15.16 vs 17.29 s).
- **Mesh quality:** uneven NavMesh triangles add replanning overhead and slightly slow PF's captures. Staleness patrols are largely unaffected by mesh quality.

**Tuning trade-off (paper).** Tighter pursuit is possible through more aggressive tuning, such as boosting the information weight on sighting and slowing its decay. The authors deliberately favored natural movement to avoid Cheat's extreme clustering and Staleness's repetitive loops.

**Emergent flanking.** Confidence decay spreads guards out, and the Information field quickly refocuses them when the player is detected. The paper credits this combination with preventing premature clustering and producing broad flanking.

> **Design interpretation:** the specific mechanism — the lead pursuer's confidence trail pushing followers into parallel corridors — is this document's explanation, not the paper's.

### 7.8 Heatmap case study: Miami (Grid environment, paper Figures 3–4)

The Miami layout is rasterized into a 26 × 21 grid and also triangulated into a partition graph. Keeping the geometry identical isolates the effect of the AI.

- **Visits:**
  - Cheat and Staleness concentrate nearly all visits on a few major corridors and neglect side passages.
  - FSM and RandomWalk spread their visits more widely, but waste effort in dead-end branches.
  - PF (both player policies) covers the map more evenly. Main routes get strong attention, mirroring Cheat's axes, and secondary corridors and junctions are patrolled regularly.
- **Attacks:**
  - PF's capture spots line up with Cheat's hotspots, and PF also makes extra flanking captures in side passages that **Cheat rarely uses**.
  - FSM and RandomWalk attack sparsely and rarely.
  - Staleness seldom captures outside the core corridors.

---

## 8. Implementation Architecture & Parameter Catalog

The system has two loops: a low-frequency field and decision tick (1 Hz, matching the paper's 1 s AI update interval), and high-frequency movement handled by the engine's navigation agents.

### 8.1 Execution pipeline

1. **Level initialization:** build $G = (V, E)$ (or the grid), cache centroids and adjacency lists, and compute $N(n) = \kappa - |\text{Nbr}(n)|$. If static decoys exist, precompute $I_{\text{static}}$.
2. **Temporal decay (each tick):** $I \leftarrow \rho I$ and $C \leftarrow \rho C$, using $0.80$ instead of $\rho$ for $C$ in dark or concealing cells. Apply $I_{\text{temp}} \leftarrow 0.8\, I_{\text{temp}}$.
3. **Sensing and injection:**
   - On detection at $p_t$, reset $I = 0$, BFS from $p_t$, set $I(n) = -I_0 \gamma_I^{d(p_t,n)}$ and snap $w_I = w_I^{\max}$. See §3.1 for the recommended re-seed rule.
   - Otherwise, set $w_I \leftarrow \max(w_I^{\text{base}}, w_I - \delta_w \Delta t)$.
   - Recompute $w_C$ and $w_N$ from the remaining budget.
   - For each guard, add $C_0 \gamma_C^{d(g_t,n)}$ to $C$.
   - Apply any event impulses (footsteps, decoys, corpses), using the signs recommended in §6.
4. **Candidate selection and smoothing (per guard):** build $C(n_t)$ (§5.1) and compute $K(x)$ over radius $\delta$ for each candidate.
5. **Dispatch:** $n_{t+1} = \arg\min K(x)$. Send the target position to the navigation agent.

> **Implementation note:** the paper doesn't say whether each guard decides from the field state before or after the other guards' moves in the same tick. Evaluating all guards against one snapshot is simplest and order-independent.

### 8.2 Parameter reference (paper Table 2 plus experiment settings)

**CPF parameters**

| Component | Symbol | Value | Purpose |
|---|---|---|---|
| Information Field | $I_0$ | 5.0 | Attraction magnitude at the sighting node |
| Information Field | $\gamma_I$ | 0.9 | Spatial decay; lower values shrink the scent radius |
| Confidence Field | $C_0$ | 1.0 | Per-guard confidence injection |
| Confidence Field | $\gamma_C$ | 0.8 | Spatial decay of guard presence |
| Field dynamics | $\rho$ | 0.95 | Temporal decay per update, shared by $I$ and $C$ |
| Kernel | $\lambda$ | 0.8 | Spatial attenuation inside the kernel |
| Kernel | $\delta$ | 3 | Neighborhood radius |
| Candidates (partition) | $R_{\text{edge}}$ | ≈ 2–3 × average inter-node distance | Lookahead threshold; no exact value given |
| Connectivity | $\kappa$ | Max graph degree (4 on grids) | Normalizing constant |
| Weights | $w_I^{\text{base}}$ | 0.4 | Base information weight |
| Weights | $w_C^{\text{base}}$ ($w_C^{\text{patrol}}$) | 0.5 | Base confidence weight |
| Weights | $w_N^{\text{base}}$ ($w_N^{\text{patrol}}$) | 0.1 | Base connectivity weight |
| Weights | $w_I^{\max}$ | 0.9 | Information weight on detection |
| Weights | $\delta_w$ | 0.05 per update | Weight decay rate back toward base |
| Tick | $\Delta t$ | 1 s | AI update and decision interval |

**Baseline parameters**

| Baseline | Parameter | Value |
|---|---|---|
| FSM | Info threshold | 1 |
| FSM | $T_{\text{Investigate}}$ | 3 s |
| FSM | $T_{\text{LoseSight}}$ | 2 s |
| FSM | Chase max time | 10 s |
| FSM | Return max time | 5 s |
| FSM | Decision interval | 1 s |
| Staleness | Staleness increment | 1 |

**Simulation settings**

| Setting | Value |
|---|---|
| Player health | 3 HP |
| Capture experiment | Player speed 120%, guard view range 80%, 60 s cap |
| Fixed-time experiment | 100% speed and view range, exactly 60 s |
| Repeats | $R = 50$ per combination |
| Backtrack window | $N = 5$ steps |

The stealth mechanic parameters are listed in §6.

### 8.3 Limitations (paper)

- **Manual tuning:** the weights and field dynamics were tuned by hand. Designer-assisted search, or limited learning for specific game styles, might improve them.
- **Mechanics only plausibility-tested:** the seven stealth mechanics were validated through hand-guided simulations, not large-scale quantitative tests. Their effect on human players has not been evaluated.
- **No explicit multi-guard coordination:** the model focuses on individual guard decisions. Coordination beyond emergent behavior from the shared fields has not been explored, and there are no tactical roles or communication.
- **NavMesh sensitivity:** the partition implementation relies on Unity's default triangulation. This is easy to reproduce but vulnerable to uneven mesh quality, and it adds replanning overhead.
- **Agent proxies, not humans:** results come from two scripted player policies. No user study was run.

### 8.4 Future work (paper)

1. Semi-automated parameter tuning to match designer goals or difficulty curves.
2. Formal user studies of perceived naturalness, challenge and immersion compared with existing techniques.
3. Better multi-guard coordination on the CPF foundation, such as explicit information sharing or specialized roles inside the field framework.
4. Larger, more complex 3D environments with richer stealth mechanics, and alternative partition strategies such as level skeletons or optimized mesh segmentation.

---

## Appendix: Revision notes

Changes from the previous version of this document:

- **Corrected to match the paper:**
  - $R_{\text{edge}}$ is based on the average inter-node distance, not triangle edge length.
  - Capture damage is 1 HP per second *per guard* in range.
  - Information propagation is triggered on "first detects"; a re-seed rule is recommended separately.
  - Distances are grid or graph shortest paths, not Manhattan.
  - The paper makes no local-minima claim for the kernel.
- **Added from the paper:**
  - SafetyGraph results
  - Metric definitions
  - FSM and Staleness parameters
  - Full Table 1 (min/max areas, grid dimensions)
  - The tuning trade-off
  - The validation caveat on the stealth mechanics
  - Future work
  - Background on prior approaches
  - Figure 1 notes
  - The source citation
- **Relabeled as design interpretation:** the §1 comparison table (with the Staleness and FSM cells corrected), the phase table in §4.2, and the flanking mechanism. Overclaims ("closely approaching" Cheat, "never reach") were toned down to the paper's wording.
- **New implementation notes on gaps in the paper:**
  - Sign of the stealth-mechanic injections
  - Combining $I_{\text{temp}}$ into $P(n)$
  - Corpse-formula symbol clashes
  - The effect of $w_N$'s sign on dead-ends
  - Coverage values above 1.0
  - The paper's AvgDist and FirstDetect claims on NavMesh
  - Tie-breaking, injection radius and guard update order
- **Formatting:** tables converted from raw CSV to Markdown, and math converted from escaped text to `$…$` / `$$…$$`.
