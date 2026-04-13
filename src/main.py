"""
Particle Swarm Optimization (PSO) - Global Version
Objective: Minimize f(x, y) = x^2 + y^2 + 25 * (sin(x) + sin(y))
Search space: (-5, 5) for both variables

Parameters:
    - Particles   : 20
    - Max iters   : 50
    - Inertia (a) : 0.4
    - Local  (b1) : 0.7
    - Global (b2) : 1.2
    - Early stop  : 10 consecutive iterations without gbest improvement
"""

import random
import math


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BOUNDS        = (-5.0, 5.0)
N_PARTICLES   = 20
MAX_ITER      = 50
INERTIA       = 0.4   # a
LOCAL_COEFF   = 0.7   # b1
GLOBAL_COEFF  = 1.2   # b2
EARLY_STOP    = 10    # consecutive iterations without improvement

# How many iterations to display at the start and end of the run.
# Set either to 0 to suppress that section, or to MAX_ITER to show all.
DISPLAY_HEAD  = 15    # first N iterations printed
DISPLAY_TAIL  = 15    # last  N iterations printed


# ---------------------------------------------------------------------------
# Objective function
# ---------------------------------------------------------------------------

def objective(x: float, y: float) -> float:
    """f(x, y) = x^2 + y^2 + 25*(sin(x) + sin(y))"""
    return x**2 + y**2 + 25.0 * (math.sin(x) + math.sin(y))


# ---------------------------------------------------------------------------
# Particle class
# ---------------------------------------------------------------------------

class Particle:
    def __init__(self, particle_id: int):
        self.id = particle_id

        # Random initial position
        self.x = random.uniform(*BOUNDS)
        self.y = random.uniform(*BOUNDS)

        # Velocity starts at zero (time 0)
        self.vx = 0.0
        self.vy = 0.0

        # Personal best — initialized with position at time 0
        self.pbest_x   = self.x
        self.pbest_y   = self.y
        self.pbest_val = objective(self.x, self.y)

    def update_velocity(self, gbest_x: float, gbest_y: float) -> None:
        """Update velocity using the PSO velocity formula."""
        r1 = random.random()
        r2 = random.random()

        self.vx = (
            INERTIA       * self.vx
            + LOCAL_COEFF  * r1 * (self.pbest_x - self.x)
            + GLOBAL_COEFF * r2 * (gbest_x       - self.x)
        )
        self.vy = (
            INERTIA       * self.vy
            + LOCAL_COEFF  * r1 * (self.pbest_y - self.y)
            + GLOBAL_COEFF * r2 * (gbest_y       - self.y)
        )

    def update_pbest(self) -> None:
        """
        Compare new position (t+1) against personal best AFTER moving.
        Must be called AFTER update_position():
        if the new position is better than the historical best, update pbest.
        """
        current_fitness = objective(self.x, self.y)
        if current_fitness < self.pbest_val:
            self.pbest_x   = self.x
            self.pbest_y   = self.y
            self.pbest_val = current_fitness

    def update_position(self) -> None:
        """Move the particle to its new position (t+1)."""
        self.x += self.vx
        self.y += self.vy


# ---------------------------------------------------------------------------
# Swarm helpers
# ---------------------------------------------------------------------------

def initialize_swarm() -> list[Particle]:
    return [Particle(i + 1) for i in range(N_PARTICLES)]


def find_gbest(swarm: list[Particle]) -> tuple[float, float, float]:
    """Return (gbest_x, gbest_y, gbest_val) from the entire swarm."""
    best = min(swarm, key=lambda p: p.pbest_val)
    return best.pbest_x, best.pbest_y, best.pbest_val


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

HEADER = (
    f"{'ID':>3} | {'x':>9} {'y':>9} | "
    f"{'vx':>9} {'vy':>9} | "
    f"{'pbest_val':>12} | "
    f"{'gbest_val':>12}"
)
SEPARATOR = "-" * len(HEADER)


def print_iteration_header(iteration: int, gbest_val: float) -> None:
    print(f"\n{'='*len(HEADER)}")
    print(f"  ITERATION {iteration:>2}   |   gbest = {gbest_val:.6f}")
    print(f"{'='*len(HEADER)}")
    print(HEADER)
    print(SEPARATOR)


def print_particle_row(pid, x, y, vx, vy, pbest_val, gbest_val) -> None:
    print(
        f"{pid:>3} | "
        f"{x:>9.5f} {y:>9.5f} | "
        f"{vx:>9.5f} {vy:>9.5f} | "
        f"{pbest_val:>12.6f} | "
        f"{gbest_val:>12.6f}"
    )


def print_snapshot(iteration: int, gbest_val: float,
                   rows: list[tuple]) -> None:
    """Print a full iteration block from a stored snapshot."""
    print_iteration_header(iteration, gbest_val)
    for (pid, x, y, vx, vy, pbest_val) in rows:
        print_particle_row(pid, x, y, vx, vy, pbest_val, gbest_val)


def print_swarm(swarm: list[Particle], gbest_val: float) -> None:
    """Print all particles in the current swarm (used for time-0)."""
    for p in swarm:
        print_particle_row(p.id, p.x, p.y, p.vx, p.vy, p.pbest_val, gbest_val)


def print_omitted_banner(first: int, last: int) -> None:
    """Visual separator between head and tail iteration blocks."""
    omitted = last - first - 1
    if omitted > 0:
        line = "~" * len(HEADER)
        print(f"\n{line}")
        print(f"  ... {omitted} iteration(s) omitted "
              f"(iterations {first + 1} – {last - 1}) ...")
        print(f"{line}")


# ---------------------------------------------------------------------------
# PSO main loop
# ---------------------------------------------------------------------------

def run_pso() -> dict:
    """
    Execute the PSO algorithm.

    Returns a dict with:
        gbest_x, gbest_y, gbest_val, iterations_run, early_stopped
    """
    random.seed(42)  # reproducible runs; remove for true randomness

    swarm = initialize_swarm()
    gbest_x, gbest_y, gbest_val = find_gbest(swarm)

    no_improve_count = 0
    prev_gbest_val   = gbest_val

    print("\n" + "="*60)
    print("  PARTICLE SWARM OPTIMIZATION — Global Version")
    print("="*60)
    print(f"  Particles   : {N_PARTICLES}")
    print(f"  Max iters   : {MAX_ITER}")
    print(f"  Inertia a   : {INERTIA}")
    print(f"  Local  b1   : {LOCAL_COEFF}")
    print(f"  Global b2   : {GLOBAL_COEFF}")
    print(f"  Early stop  : {EARLY_STOP} iters without improvement")
    print(f"  Display     : first {DISPLAY_HEAD} + last {DISPLAY_TAIL} iterations")
    print("="*60)

    # --- Time 0: always shown ---
    print_iteration_header(0, gbest_val)
    print_swarm(swarm, gbest_val)

    # Store all snapshots in memory; decide what to print at the end
    snapshots: list[tuple] = []

    for iteration in range(1, MAX_ITER + 1):

        # Phase 1 — move first, then compare new position against pbest
        for p in swarm:
            p.update_velocity(gbest_x, gbest_y)   # 1. compute v(t+1)
            p.update_position()                   # 2. move to x(t+1)
            p.update_pbest()                      # 3. if x(t+1) is better than pbest, update

        # Phase 2 — gbest updated AFTER all particles have moved
        gbest_x, gbest_y, gbest_val = find_gbest(swarm)

        # Save lightweight snapshot
        snapshots.append((
            iteration,
            gbest_val,
            [(p.id, p.x, p.y, p.vx, p.vy, p.pbest_val) for p in swarm],
        ))

        # Early stopping check
        if gbest_val < prev_gbest_val:
            no_improve_count = 0
            prev_gbest_val   = gbest_val
        else:
            no_improve_count += 1

        if no_improve_count >= EARLY_STOP:
            print(f"\n[!] Early stop triggered after iteration {iteration}: "
                  f"gbest unchanged for {EARLY_STOP} consecutive iterations.")
            break

    # --- Print selected iterations ---
    total_iters  = len(snapshots)
    head_end     = min(DISPLAY_HEAD, total_iters)          # last head index (exclusive)
    tail_start   = max(total_iters - DISPLAY_TAIL, head_end)  # first tail index

    # Head block
    for snap in snapshots[:head_end]:
        print_snapshot(*snap)

    # Omitted banner (only when there is a real gap)
    if tail_start > head_end:
        print_omitted_banner(
            snapshots[head_end - 1][0],   # last printed head iteration number
            snapshots[tail_start][0],     # first printed tail iteration number
        )

    # Tail block (skip iterations already printed in head)
    for snap in snapshots[tail_start:]:
        print_snapshot(*snap)

    # --- Final result ---
    final_iter = snapshots[-1][0]
    print("\n" + "="*60)
    print("  RESULT")
    print("="*60)
    print(f"  Best position : x = {gbest_x:.6f},  y = {gbest_y:.6f}")
    print(f"  Minimum f(x,y): {gbest_val:.6f}")
    print(f"  Iterations run: {final_iter}")
    print(f"  Early stopped : {'Yes' if no_improve_count >= EARLY_STOP else 'No'}")
    print("="*60)

    return {
        "gbest_x"       : gbest_x,
        "gbest_y"       : gbest_y,
        "gbest_val"     : gbest_val,
        "iterations_run": final_iter,
        "early_stopped" : no_improve_count >= EARLY_STOP,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    result = run_pso()
