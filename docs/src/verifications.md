# Verifications

How do we know that we can trust results from this package? Here are some of the steps we've taken to ensure that results are accurate.

## Exact enumeration for small systems

We exactly enumerate small Ising systems, reusing the existing lattice code. The number of states grows as $2^N$, so only quite modest sizes are feasible.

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
