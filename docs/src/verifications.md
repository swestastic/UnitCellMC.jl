# Verifications

How do we know that we can trust results from this package? Here are some of the steps we've taken to ensure that results are accurate.

## Exact enumeration for small Ising systems

**Pros:**

- Any geometry we want
- Supports h=0 and h!=0

**Cons:**

- Limited to small system sizes
- For local-update algorithms, multiple MC runs must be averaged to recover exact enumeration results for  $\langle M \rangle$ and $\chi$.


We exactly enumerate small Ising systems, reusing the existing lattice code. The number of states grows as $2^N$, so only quite modest sizes are feasible.

**Figure parameters:** 4×4 periodic square lattice ($N=16$), $J=1$, $h=0$;
65,536 enumerated configurations; MC temperatures `4.0:-0.25:1.0`;
`n_runs = 8`, `n_thermalization = 5000`, `n_measurements = 10000` per run,
`n_bins = 25`, `n_pilot = 2000`, autotuned `n_unmeasured`, `seed = 1234`, and
`simulated_annealing = false`.

![Exact enumeration compared with Metropolis, Glauber, heatbath, Wolff, and Swendsen–Wang results for energy, magnetization squared, specific heat, and magnetic susceptibility on a 4×4 periodic square Ising lattice.](assets/ising_exact_enumeration_square_4x4.png)

| N_sites | Memory Required |
| --- | --- |
| 10 | 1.02KB |
| 20 | 1.05MB |
| 30 | 1.07GB |
| 40 | 1.10TB |

Note that these numbers do not account for additional overhead required by the operating system, Julia, or other necessary parts of the UnitCellMC.jl code. This is strictly for the size required to store all possible configurations in memory.

The Hamiltonian of the Ising model:

```math
H(\{S\}) = -J \sum_{\langle i,j \rangle} S_i S_j - \sum_{i=1}^{N} h_i S_i,
```

Partition function:

```math
Z(\beta) = \sum_{\{S\}} e^{-\beta H(\{S\})}.
```

Exact enumeration evaluates the energy $H(\{S\})$ of every state and accumulates its Boltzmann weight $e^{-\beta H(\{S\})}$ into $Z$.

Since UnitCellMC.jl stores the spins in a 1D array regardless of lattice geometry, these configurations are easy to generate using bitwise operators:

```julia
function generate_states(n_sites)

    states = Vector{Vector{Int8}}(undef, 2^n_sites)

    for config_int in 0:(2^n_sites - 1)
        spins = Int8[
            2 * ((config_int >> i) & 1) - 1
            for i in 0:n_sites-1
        ]

        states[config_int + 1] = spins
    end

    return states
end
```

### Observable calculation

The expectation value of an observable is

```math
\langle \mathcal{O} \rangle = \frac{1}{Z} \sum_{\{S\}} \mathcal{O}(\{S\}) e^{-\beta H(\{S\})}.
```

Some examples:

**Energy:**

```math
\langle E \rangle = \frac{1}{Z} \sum_{\{S\}} H(\{S\}) \, e^{-\beta H(\{S\})} = -\frac{\partial \ln Z}{\partial \beta}.
```

**Specific Heat:**

```math
C_v = \frac{\partial \langle E \rangle}{\partial T} = \beta^2 \left( \langle E^2 \rangle - \langle E \rangle^2 \right).
```

**Magnetization:**

```math
\langle M \rangle = \frac{1}{Z} \sum_{\{S\}} M(\{S\})  e^{-\beta H(\{S\})},
```

where $M(\{S\}) = \sum_i S_i$ is the instantaneous magnetization of a configuration.

Note: at $h=0$, every configuration $\{S\}$ has a degenerate partner $\{-S\}$ with the same energy, so exact enumeration sums both with equal weights, giving $\langle M \rangle = 0$ at any temperature.

A single MC run instead has $\langle M \rangle = 0$ for $T>T_c$, while for $T < T_c$ it falls into one of the two symmetry-related phases, $\langle M \rangle / N = \pm m$ with $m$ the spontaneous magnetization per site. Averaging over many runs recovers $\langle M \rangle = 0$ for all $T$.

**Susceptibility**

```math
\chi = \beta \left( \langle M^2 \rangle - \langle M \rangle^2 \right),
```

which, at $h=0$, reduces to $\chi = \beta \langle M^2 \rangle$ due to the symmetry above.

## Transfer matrices for one-dimensional chains

**Pros:**

- Works for continuous models, where exact enumeration doesn't

**Cons:**

- h=0 only
- Periodic 1D chain geometry only

For a periodic chain with nearest-neighbor coupling $J$ and zero field, the
Boltzmann weight can be written as a product of local transfer kernels. With
$K = J/T$ and unit spin $\mathbf{u}_i$,

```math
T_{\mathbf{u},\mathbf{v}} = \exp(K\,\mathbf{u}\cdot\mathbf{v}),
\qquad
Z = \operatorname{Tr}(T^N).
```

For Ising and clock spins, $T$ is a finite matrix. For XY and Heisenberg spins,
it is an integral operator over the circle or sphere. If its eigenvalues are
$\lambda_\alpha$ with degeneracies $d_\alpha$, then

```math
Z = \sum_\alpha d_\alpha \lambda_\alpha^N,
\qquad
\langle e \rangle = -\frac{J}{N}\partial_K \ln Z,
\qquad
\frac{C}{N} = \frac{J^2}{NT^2}\partial_K^2 \ln Z.
```

Operator insertions into the same transfer product give the spin correlations
$c(r) = \langle \mathbf{u}_0\cdot\mathbf{u}_r\rangle$. Translation invariance
then gives

```math
\langle m^2 \rangle = \frac{1}{N}\sum_{r=0}^{N-1} c(r),
\qquad
\chi = \frac{N\langle m^2\rangle}{T}
```

at zero field. The spectra used here are:

- **Ising:** $\lambda_\pm = 2\cosh K,\;2\sinh K$.
- **XY:** $\lambda_n = 2\pi I_n(K)$, where $I_n$ is a modified Bessel function.
- **$q$-state clock:** $\lambda_k = \sum_{r=0}^{q-1}
  \exp[K\cos(2\pi r/q)]\exp(2\pi ikr/q)$.
- **Heisenberg:** $\lambda_l = 4\pi i_l(K)$ with degeneracy $2l+1$, where $i_l$
  is a modified spherical Bessel function.

The Bessel spectra are truncated at machine precision; the clock spectrum is
evaluated directly. Although these references use chains, transfer matrices can
also treat finite-width strips in higher dimensions, at a cost exponential in
the cross-section.

The following comparisons use $N=16$, $J=1$, and $h=0$; the clock model uses
$q=6$. Solid lines are exact transfer-matrix results and markers are Monte Carlo
measurements. XY and Heisenberg also include a heatbath/overrelaxation cycle.

### Ising chain

**Figure parameters:** periodic 16-site chain, $J=1$, $h=0$; temperatures
`2.5:-0.25:0.75`; `n_runs = 8`, `n_thermalization = 2000`,
`n_measurements = 10000` per run, `n_bins = 25`, `n_pilot = 2000`, autotuned
`n_unmeasured`, `seed = 1234`, and `simulated_annealing = false`.

![Transfer-matrix and Monte Carlo energy, magnetization squared, specific heat, and susceptibility for the 16-site Ising chain.](assets/transfer_matrix_ising_summary.png)

### XY chain

**Figure parameters:** periodic 16-site chain, $J=1$, $h=0$; temperatures
`2.5:-0.25:0.75`; `n_runs = 8`, `n_thermalization = 2000`,
`n_measurements = 10000` per run, `n_bins = 25`, `n_pilot = 2000`, autotuned
`n_unmeasured`, `seed = 1234`, and `simulated_annealing = false`.

![Transfer-matrix and Monte Carlo energy, magnetization squared, specific heat, and susceptibility for the 16-site XY chain.](assets/transfer_matrix_xy_summary.png)

### Six-state clock chain

**Figure parameters:** periodic 16-site chain, $q=6$, $J=1$, $h=0$; temperatures
`2.5:-0.25:0.75`; `n_runs = 8`, `n_thermalization = 2000`,
`n_measurements = 10000` per run, `n_bins = 25`, `n_pilot = 2000`, autotuned
`n_unmeasured`, `seed = 1234`, and `simulated_annealing = false`.

![Transfer-matrix and Monte Carlo energy, magnetization squared, specific heat, and susceptibility for the 16-site six-state clock chain.](assets/transfer_matrix_clock_q6_summary.png)

### Heisenberg chain

**Figure parameters:** periodic 16-site chain, $J=1$, $h=0$; temperatures
`2.5:-0.25:0.75`; `n_runs = 8`, `n_thermalization = 2000`,
`n_measurements = 10000` per run, `n_bins = 25`, `n_pilot = 2000`, autotuned
`n_unmeasured`, `seed = 1234`, and `simulated_annealing = false`.

![Transfer-matrix and Monte Carlo energy, magnetization squared, specific heat, and susceptibility for the 16-site Heisenberg chain.](assets/transfer_matrix_heisenberg_summary.png)
