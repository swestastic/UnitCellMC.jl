# Getting Started

## Installation

Install [UnitCellMC.jl](https://github.com/swestastic/UnitCellMC.jl)
from the Julia REPL:

```julia
julia> ]
pkg> add UnitCellMC
```

or via `Pkg`:

```julia
julia> using Pkg; Pkg.add("UnitCellMC")
```

The user-facing API is exported, so `using UnitCellMC` is enough for a
standard run. Lattice types (`UnitCell`, `Lattice`, `Bond`) come from
LatticeUtilities, which must be loaded separately. The tutorials alias
both modules and use qualified names:

```julia
import UnitCellMC as ucmc
import LatticeUtilities as lu
```

Equivalently:

```julia
using UnitCellMC
using LatticeUtilities
```

## Basic Workflow

A typical simulation consists of:

1. Define a lattice geometry.
2. Define a model.
3. Define the simulation parameters.
4. Select a Monte Carlo algorithm.
5. Run the simulation.
6. Analyze the measurements.

The [`UnitCellMC.sweep_Ts`](@ref) driver automates this workflow over
an array of temperatures, including binning, jackknife error
estimation, and CSV output. See the
[Ising Model 2D Square Lattice](@ref) tutorial or the `examples/`
directory for complete scripts.
