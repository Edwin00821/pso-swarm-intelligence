# pso-swarm-intelligence

A clean, modular implementation of the **Particle Swarm Optimization (PSO)** algorithm in Python. Built as a Swarm Intelligence course assignment.

---

## Table of contents

- [What is PSO?](#what-is-pso)
- [How the algorithm works](#how-the-algorithm-works)
- [Implementation decisions](#implementation-decisions)
- [Problem definition](#problem-definition)
- [Parameters](#parameters)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Sample output](#sample-output)

---

## What is PSO?

Particle Swarm Optimization is a population-based metaheuristic inspired by the collective movement of bird flocks and fish schools. A set of candidate solutions — called **particles** — moves through the search space guided by two forces:

- **Cognitive force** — attraction toward the best position the particle itself has ever visited (`pbest`).
- **Social force** — attraction toward the best position any particle in the swarm has ever visited (`gbest`).

Over successive iterations, the swarm collectively converges toward the global optimum of the objective function without requiring gradient information.

---

## How the algorithm works

### Initialization (time 0)

Each particle is placed at a random position within the search bounds and assigned zero initial velocity. Its personal best (`pbest`) is set to that starting position.

```
for each particle i:
    x_i  ← random position in (lower, upper)
    v_i  ← 0
    pbest_i ← x_i
gbest ← best pbest across all particles
```

### Iteration loop

Each iteration runs in two strictly separated phases.

**Phase 1 — all particles move**

For every particle, in order:

1. **Update velocity** using the PSO formula:

$$v_i(t+1) = a \cdot v_i(t) + b_1 \cdot r_1 \cdot (pbest_i - x_i(t)) + b_2 \cdot r_2 \cdot (gbest - x_i(t))$$

where $r_1, r_2 \in [0, 1]$ are fresh random numbers drawn each iteration.

2. **Update position**:

$$x_i(t+1) = x_i(t) + v_i(t+1)$$

3. **Update `pbest`**: evaluate $f(x_i(t+1))$. If the new position is better than the particle's historical best, replace `pbest`.

**Phase 2 — update `gbest`**

After **all** particles have finished moving, `gbest` is recalculated as the best `pbest` across the entire swarm. This synchronization ensures no particle benefits mid-iteration from another particle's move in the same iteration.

### Early stopping

If `gbest` does not improve for 10 consecutive iterations the run terminates early, avoiding unnecessary computation once the swarm has converged.

---

## Implementation decisions

### Why `update_pbest` is called after `update_position`

```python
# Inside the per-particle loop — order matters
p.update_velocity(gbest_x, gbest_y)   # 1. compute v(t+1)
p.update_position()                   # 2. move to x(t+1)
p.update_pbest()                      # 3. compare NEW position against history
```

`pbest` represents the best position a particle has **discovered so far**. A particle can only discover a position after it arrives there, so the evaluation must happen on the new position `x(t+1)`, not on `x(t)` before the move. This matches the standard PSO definition and ensures temporal consistency between the position and the fitness value stored in `pbest`.

### Why `gbest` is updated after all particles move (global synchronization)

```python
# Phase 1 — every particle moves using the SAME gbest from the previous iteration
for p in swarm:
    p.update_velocity(gbest_x, gbest_y)
    p.update_position()
    p.update_pbest()

# Phase 2 — gbest is recalculated only once, after the full sweep
gbest_x, gbest_y, gbest_val = find_gbest(swarm)
```

This is the **global version** of PSO. All particles share a single `gbest` that is frozen for the duration of each iteration. Updating `gbest` mid-iteration would give later particles an unfair advantage (they would use a more up-to-date attractor) and would make results dependent on the arbitrary order in which particles are processed. The frozen-then-update approach is deterministic and reproducible.

### Why `pbest` is the best **historical** position, not the best of the current iteration

```python
def update_pbest(self) -> None:
    current_fitness = objective(self.x, self.y)
    if current_fitness < self.pbest_val:   # strictly better than all-time best
        self.pbest_x   = self.x
        self.pbest_y   = self.y
        self.pbest_val = current_fitness
```

`pbest` is a memory: it accumulates the best discovery across every iteration, not just the current one. If a particle lands on a worse position in iteration 10, its `pbest` correctly stays at whatever better position it found in iteration 3. This gives the cognitive term a stable attractor that reflects the particle's full exploration history.

### Why `r1` and `r2` are shared across x and y

Both velocity components in the same iteration use the **same** pair of random numbers:

```python
r1 = random.random()
r2 = random.random()

self.vx = INERTIA * self.vx + LOCAL_COEFF  * r1 * (self.pbest_x - self.x) + ...
self.vy = INERTIA * self.vy + LOCAL_COEFF  * r1 * (self.pbest_y - self.y) + ...
```

This preserves directional consistency: the cognitive and social impulses pull the particle with the same relative strength in both dimensions simultaneously.

### Modular structure

The code is split into four independent layers so each concern can be tested, swapped, or extended in isolation:

| Layer | Responsibility |
|---|---|
| `objective()` | Pure function — easy to replace with any other target |
| `Particle` class | Encapsulates position, velocity, pbest, and all update logic |
| Swarm helpers | `initialize_swarm`, `find_gbest` — operate on collections of particles |
| Display helpers | `print_snapshot`, `print_swarm`, `print_omitted_banner` — no coupling to algorithm logic |

---

## Problem definition

**Objective:** minimize

$$f(x, y) = x^2 + y^2 + 25 \cdot (\sin(x) + \sin(y))$$

**Search space:** $x, y \in (-5, 5)$

The function combines a convex bowl ($x^2 + y^2$) with an oscillating sinusoidal term ($25 \cdot \sin$), creating multiple local minima. The global minimum is near $x = y \approx -1.4542$, where the negative contribution of $\sin$ outweighs the quadratic cost.

---

## Parameters

All parameters are defined at the top of `src/main.py` and can be changed without touching any other part of the code.

| Constant | Default | Description |
|---|---|---|
| `BOUNDS` | `(-5.0, 5.0)` | Search space limits for both variables |
| `N_PARTICLES` | `20` | Number of particles in the swarm |
| `MAX_ITER` | `50` | Maximum number of iterations |
| `INERTIA` | `0.4` | Weight applied to the previous velocity (`a`) |
| `LOCAL_COEFF` | `0.7` | Cognitive learning rate (`b1`) |
| `GLOBAL_COEFF` | `1.2` | Social learning rate (`b2`) |
| `EARLY_STOP` | `10` | Consecutive iterations without gbest improvement before halting |
| `DISPLAY_HEAD` | `15` | Number of first iterations printed to console |
| `DISPLAY_TAIL` | `15` | Number of last iterations printed to console |

Setting `DISPLAY_HEAD` or `DISPLAY_TAIL` to `MAX_ITER` prints every iteration. Setting either to `0` suppresses that section entirely.

---

## Project structure

```
pso-swarm-intelligence/
└── src/
    └── main.py   # full implementation — no external dependencies
```

No third-party libraries are required. The implementation uses only Python's standard library (`random`, `math`).

---

## Getting started

**Requirements:** Python 3.10 or higher (uses built-in generics like `list[Particle]`).

```bash
# Clone the repository
git clone https://github.com/your-username/pso-swarm-intelligence.git
cd pso-swarm-intelligence

# Run
python src/main.py
```

---

## Sample output

```
============================================================
  PARTICLE SWARM OPTIMIZATION — Global Version
============================================================
  Particles   : 20
  Max iters   : 50
  Inertia a   : 0.4
  Local  b1   : 0.7
  Global b2   : 1.2
  Early stop  : 10 iters without improvement
  Display     : first 15 + last 15 iterations
============================================================

===========================================================
  ITERATION  0   |   gbest = -35.724110
===========================================================
 ID |         x         y |        vx        vy |    pbest_val |    gbest_val
-----------------------------------------------------------
  1 |  -2.10000   1.70000 |   0.00000   0.00000 |   -35.724110 |   -35.724110
  2 |   0.78000   2.20000 |   0.00000   0.00000 |    -4.821033 |   -35.724110
 ...

~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  ... 20 iteration(s) omitted (iterations 16 – 35) ...
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

  ITERATION 36   |   gbest = -45.431095
 ...
  ITERATION 50   |   gbest = -45.431122

============================================================
  RESULT
============================================================
  Best position : x = -1.454197,  y = -1.454197
  Minimum f(x,y): -45.431122
  Iterations run: 50
  Early stopped : No
============================================================
```
