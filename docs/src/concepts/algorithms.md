# Algorithms

## Metropolis-Hastings

The Metropolis-Hastings algorithm is a single-spin-flip algorithm, which sweeps through the lattice and updates sites one at a time. One Monte Carlo step:

- Select a site $i$ on the lattice.
- Pick a new value for the site
  - **Ising model**: $s_i = +1 \rightarrow s_i = -1$ or $s_i = -1 \rightarrow s_i = +1$
- Calculate the change in energy $\Delta E$
  - **Ising model**: $\Delta E = 2 \sum_{j} J_{ij}s_i s_j + 2 h s_i$, where the sum runs over the sites $j$ bonded to $i$, $J_{ij}$ is the bond strength, and $h$ the field strength.
- Draw a random number $r\in[0,1]$
- Accept the update with probability $\text{min}(1,e^{-\beta\Delta E})$, where $\beta=\frac{1}{T}$.

### Proposal schemes

The first step — selecting the site — is independent of the acceptance rule and is controlled by the algorithm's proposal scheme (`MetropolisAlgorithm(RandomProposal())` is the default):

- `RandomProposal()`: every update draws a site uniformly at random.
- `SequentialProposal()`: updates visit the sites in site-index order, so one sweep attempts every site exactly once. Since LatticeUtilities.jl numbers sites in column-major unit-cell order, consecutive updates target neighboring sites — on a square lattice the sweep proceeds column by column.
- `CheckerboardProposal()`: for bipartite lattices, sites are 2-colored so that no bond connects same-color sites, and each sweep updates one color, then the other. Same-color sites share no bonds, so updates within each half-sweep do not interact directly. A non-bipartite lattice (e.g. triangular) is rejected with an error when the run starts.
- `ColoredProposal(k)`: the same idea with up to `k` colors, for lattices that need more than two — e.g. `ColoredProposal(3)` for the triangular or kagome lattices. The coloring is a greedy (DSATUR) heuristic; if `k` colors cannot color the lattice, the run fails with an error when it starts.

Each single-site update satisfies detailed balance in every scheme, so the completed sweep leaves the Boltzmann distribution invariant; the schemes differ only in visiting order, and hence in how successive measurements are correlated — comparing them is a simple way to study how site-selection order affects autocorrelation times. The scheme is orthogonal to the acceptance rule: `GlauberAlgorithm(SequentialProposal())` works the same way.

## Glauber

The Glauber algorithm uses the same trial moves as Metropolis-Hastings (a spin flip for Ising, a uniformly random new angle for XY, one of the other $q - 1$ states for the clock model); only the acceptance rule differs:

- Accept the update with probability $\frac{1}{1 + e^{\beta\Delta E}}$, where $\beta=\frac{1}{T}$.

The proposals are symmetric, so detailed balance holds. Unlike Metropolis, energy-lowering moves are not accepted with certainty, and a move with $\Delta E = 0$ is accepted with probability $1/2$. For the Ising model a Glauber spin flip is equivalent to a heatbath update of the chosen spin.

## Heatbath

The heatbath algorithm is a single-site update with no acceptance test: the visited site is assigned a new value drawn directly from its single-site conditional distribution — the Boltzmann distribution in the local field $\mathbf{H}_i = \sum_j J_{ij} s_j + \mathbf{h}_i$ of its frozen neighbors:

- **Ising model**: $P(s_i = +1) = \frac{e^{H_i/T}}{2\cosh(H_i/T)}$ — exactly the Glauber transition kernel, so heatbath and Glauber updates coincide for Ising.
- **Clock model**: the $q$ Boltzmann weights
  $w_n = \exp\!\big[\big(A\cos\theta_n + B\sin\theta_n\big)/T\big]$, with
  $A = h_i + \sum_j J_{ij}\cos\theta_j$ and $B = \sum_j J_{ij}\sin\theta_j$,
  are enumerated and sampled directly.
- **XY model**: the conditional angle distribution is the von Mises law
  $p(\theta_i) \propto e^{\kappa\cos(\theta_i - \phi_i)}$ with concentration
  $\kappa = |\mathbf{H}_i|/T$ about the local-field direction $\phi_i$,
  sampled by the Best–Fisher rejection algorithm.
- **Heisenberg model**: the conditional is the Fisher (Langevin)
  distribution $p(s_i) \propto e^{\kappa\, \hat{H}_i \cdot s_i}$ on the unit
  sphere, sampled exactly by inverting the polar-angle cumulative
  distribution.

Since the draw is the exact conditional, every update leaves the Boltzmann distribution invariant regardless of the site's previous value. There is no acceptance ratio; the per-update diagnostic is the *change ratio*, the fraction of updates that actually changed the site's value (only discrete models can redraw the current value).

## Overrelaxation

Overrelaxation is a deterministic, energy-conserving single-site update for the continuous spin models (XY, Heisenberg): the visited site's spin is reflected about its local field $\mathbf{H}_i$,

$$s_i \mapsto 2\, (s_i \cdot \hat{H}_i)\, \hat{H}_i - s_i,$$

which for the XY model is the angle map $\theta_i \mapsto 2\phi_i - \theta_i$ about the local-field direction $\phi_i$. The reflection preserves $s_i \cdot \mathbf{H}_i$, moving the spin along the constant-energy orbit of its local field: the update is always applied, satisfies detailed balance trivially ($\Delta E = 0$), and is an involution. A site with a vanishing local field is left unchanged.

Because energy is conserved, overrelaxation is **not ergodic by itself** — the chain is confined to a constant-energy shell — so it must be alternated with a thermalizing algorithm. The standard recipe is one heatbath sweep followed by a few overrelaxation sweeps, which decorrelates configurations much faster than heatbath alone near criticality. Compose the mix with an [`AlgorithmCycle`](@ref), which every sweep driver accepts in place of a single algorithm:

```julia
cycle = AlgorithmCycle(HeatbathAlgorithm(), OverrelaxationAlgorithm() => 3)
run_simulation(cycle, model, geometry, state, container, parameters)
```

The update is deterministic, so overrelaxation reports no diagnostics.

## Wolff Cluster

The Wolff algorithm grows and flips one connected cluster at a time. For the zero-field ferromagnetic Ising model:

- Select a random seed site.
- Visit neighboring sites with the same spin.
- Add each such neighbor with probability $1-e^{-2J_{ij}/T}$.
- Flip every spin in the completed cluster.

Cluster traversal is model-independent: the model supplies the bond activation probability and the operation that applies a completed cluster, so other discrete or continuous spin models can reuse the interface.

## Swendsen-Wang Cluster

The Swendsen-Wang algorithm builds all clusters before updating the state:

- Activate each compatible bond with probability $1-e^{-2J_{ij}/T}$.
- Find the connected components of the activated-bond graph.
- Assign each cluster a new allowed orientation.

As with Wolff, bond activation and cluster mutation are model hooks; the algorithm itself only handles bond traversal and connected-component finding.

## Combining algorithms

An [`AlgorithmCycle`](@ref) composes several algorithms into one: a sweep of the cycle is one sweep of each entry, in order, and every sweep driver (`run_simulation`, `sweep_Ts`, `tempering_sweep`, `autotune_binning`) accepts a cycle anywhere a single algorithm goes. Each entry's update leaves the Boltzmann distribution invariant, so the composition is a valid sampler as long as at least one entry is ergodic on its own. Typical uses:

```julia
# Interleave cluster and local updates: one Wolff cluster update, then one
# Metropolis sweep, per cycle
AlgorithmCycle(WolffAlgorithm(), MetropolisAlgorithm())

# Alternate a thermalizing algorithm with overrelaxation: one heatbath
# sweep, then three energy-conserving reflection sweeps, per cycle
AlgorithmCycle(HeatbathAlgorithm(), OverrelaxationAlgorithm() => 3)
```

Per-sweep diagnostics are namespaced per entry — the first cycle above records `:wolff_cluster_size` and `:metropolis_acceptance_ratio` — and results directories are labeled with the composition (e.g. `WolffAlgorithm+MetropolisAlgorithm`).
