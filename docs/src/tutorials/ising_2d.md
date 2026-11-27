# Ising Model 2D Square Lattice

A complete standalone script using autotuned binning and parallel independent runs is available at [`examples/ising_square.jl`](https://github.com/swestastic/UnitCellMC.jl/blob/main/examples/ising_square.jl).

This example simulates the nearest-neighbor Ising model on a square lattice, with Hamiltonian

```math
H = -\sum_{\langle i, j \rangle} J_{ij} \sigma_i \sigma_j - \sum_i h_i \sigma_i,
```

with coupling $J_{ij}$ between sites $i$ and $j$, spin $\sigma_i = \pm 1$, and field $h_i$.

## Import Packages

```julia
import UnitCellMC as ucmc
import LatticeUtilities as lu
```

## Set the Global RNG Seed

Every random draw in a run — the initial spins, every Monte Carlo update, and each of the parallel `n_runs` in `sweep_Ts` — comes from Julia's global RNG unless an explicit `rng` keyword is passed. Seed it once at the top of the script to make the whole simulation reproducible:

```julia
seed = 1234
ucmc.set_global_seed!(seed)
```

Rerunning with the same seed and inputs gives identical results at any thread count. Use a different seed for a statistically independent run, or call `ucmc.set_global_seed!()` with no argument to draw a random seed. Either way the seed is written to the `metadata.txt` of every results folder, together with the Julia version (seeded random streams can change between Julia releases), so each saved run records how to recreate it. Seeding with `Random.seed!` directly also makes runs reproducible, but the seed is then recorded as `unknown`.

## Initialize Geometry

Use a grid of 10 unit cells along each lattice vector:

```julia
Lx = 10
Ly = 10
L = [Lx, Ly]
```

The basis vectors give the site positions within the unit cell — here a single site at $(0,0)$ — and the lattice vectors tile the unit cell into the full lattice:

```julia
lattice_vectors = [[1.0, 0.0], [0.0, 1.0]]
basis_vectors = [[0.0, 0.0]]
```

Next, initialize the `unit_cell` and `lattice`; `periodic` sets the boundary condition along each lattice vector:

```julia
unit_cell = lu.UnitCell(
    lattice_vecs = lattice_vectors,
    basis_vecs = basis_vectors
)

lattice = lu.Lattice(
    L = L,
    periodic = [true, true]
)
```

Now create the bonds between sites and build the `Geometry`:

```julia
bond_1 = lu.Bond(orbitals = (1, 1), displacement = [1, 0]) # bond along x̂
bond_2 = lu.Bond(orbitals = (1, 1), displacement = [0, 1]) # bond along ŷ

bonds = [bond_1, bond_2]

geometry = ucmc.Geometry(unit_cell, lattice, bonds)

n_sites = lu.nsites(unit_cell, lattice)
```

## Initialize State

`J` holds one coupling per bond in `bonds` (matched by index), and `h` one field value per unit-cell site:

```julia
J1 = 1.0 # Coupling strength along ̂x
J2 = 1.0 # Coupling strength along ̂y
J = [J1, J2]
h = [0.0] # External magnetic field strength per unit-cell site
```

`initialize_state` creates an `IsingState` with a random spin configuration and the corresponding energy $E$ and magnetization $M$:

```julia
model = ucmc.IsingModel(J, h)
state = ucmc.initialize_state(model, geometry) # random spin configuration
```

## Choosing the update algorithm

This example uses the Metropolis-Hastings algorithm:

```julia
algorithm = ucmc.MetropolisAlgorithm()
```

## Setting Simulation Parameters

```julia
n_thermalization = 10_000 # warmup / thermalization sweeps before measurements
n_measurements = 10_000 # number of sweeps (L**2 Metropolis steps per sweep) to perform measurements
n_unmeasured = 5 # number of unmeasured sweeps between each measurement to reduce autocorrelation
n_bins = 100 # number of bins for jackknife error estimation
T = 2.27 # Temperature to evaluate
```

These are stored in an immutable `SimulationParameters`. When sweeping over multiple temperatures (below), a new `SimulationParameters` is created per temperature, overwriting `T`.

```julia
parameters = ucmc.SimulationParameters(T, n_thermalization, n_measurements, n_unmeasured, n_bins)
```

## The Simulation Loop

Two drivers are used below. `MC_Sweep!` performs one Monte Carlo sweep: `n_sites` single-site `step!` updates for a local-update algorithm like Metropolis, or a single cluster update for the Wolff and Swendsen-Wang algorithms, since one cluster update already moves a macroscopic fraction of the lattice. This convention is defined by `steps_per_sweep`, which you can extend for custom algorithms. During the sweep, per-update diagnostics (e.g. the Metropolis acceptance ratio) are accumulated into `UpdateStatistic`s.

```julia
stats = (ucmc.UpdateStatistic(:acceptance_ratio),) # one per requested diagnostic
ucmc.MC_Sweep!(algorithm, model, geometry, state, container, parameters.T, stats)
```

(`container` is the measurement container constructed below; `MC_Sweep!` reads only which diagnostics it requests.)

`run_simulation` handles the full cycle — warmup, measurement, and decorrelation sweeps — and returns the filled measurement container.

```julia
ucmc.run_simulation(algorithm, model, geometry, state, container, parameters)
```

## Running the Simulation

### Single Temperature Runs

For a single temperature, create a measurement container and run the simulation:

```julia
container = ucmc.MeasurementContainer(model, geometry, n_measurements, n_bins;
    measurements = Symbol[], # set to [:raw_correlation] or [:connected_correlation] for 2-site correlation functions
    diagnostics = [:acceptance_ratio]
)
container = ucmc.run_simulation(algorithm, model, geometry, state, container, parameters)
```

`analyze` performs the binning and errorbar calculation:

```julia
processed_results = ucmc.analyze(container, T, n_sites)
```

and `save_results` writes the results to a CSV file:

```julia
ucmc.save_results(model, algorithm, geometry, T, processed_results, parameters)
```

### Multiple Temperature Run

For multiple temperatures, `sweep_Ts` initializes a new `SimulationParameters` and measurement container at each temperature, runs `run_simulation` and `analyze`, and saves the combined results with `save_sweep_results` (change the output directory with the `root` keyword, or skip saving with `save = false`).

With `simulated_annealing = true` the configuration is preserved between temperatures; with `false` each temperature starts from a new random configuration. Create the temperature grid:

```julia
Ts = collect(3.0:-0.1:1.0) # Evenly spaced temperatures from T = 3.0 to T = 1.0
```

With annealing, it is best to start at the highest temperature and decrease — not enforced, but it gives the best results.

Finally, call `sweep_Ts` to run the full simulation:

```julia
sweep_results = ucmc.sweep_Ts(
    algorithm, model, geometry, state,
    n_thermalization, n_measurements, n_unmeasured, n_bins, Ts;
    simulated_annealing = true,
    measurements = [:connected_correlation], # enable connected correlation measurements
    # measurements = Symbol[],
    diagnostics = [:acceptance_ratio]
)
```

Set `n_runs` (e.g. `n_runs = 20`) to average over several independent runs at each temperature. The bins of all runs are merged before the jackknife analysis, so the error bars reflect variance between independent runs as well as within them. The runs execute in parallel over Julia threads; start Julia with `--threads auto` to benefit.

- With `simulated_annealing = true`, each run anneals its own configuration across the sweep, so the `n_runs` runs at each temperature are the parallel unit.
- With `false`, every (temperature, run) pair is independent, so all `length(Ts) * n_runs` simulations form a single parallel pool.

Before the threads start, `sweep_Ts` draws one seed per simulation from the global RNG (or its `rng` keyword) and gives every simulation its own generator, so results are reproducible from the seed set above, independent of the thread count.

Results are saved to an output folder in CSV format, ready for plotting.
