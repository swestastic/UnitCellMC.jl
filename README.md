# UnitCellMC.jl

[![CI (main)](https://github.com/swestastic/UnitCellMC.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/swestastic/UnitCellMC.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![coverage](https://codecov.io/gh/swestastic/UnitCellMC.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/swestastic/UnitCellMC.jl)
[![docs](https://img.shields.io/badge/docs-stable-blue.svg)](https://swestastic.github.io/UnitCellMC.jl/stable/)
[![docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://swestastic.github.io/UnitCellMC.jl/dev/)

Classical Markov Chain Monte Carlo simulations of spin models with user-defined lattice geometries.

## Features

- **Models:** Ising, XY, q-state clock, and Heisenberg with per-bond couplings and per-site external fields
- **Algorithms:** Metropolis, Glauber, heatbath, overrelaxation (XY/Heisenberg), Wolff (single-cluster), and Swendsen-Wang — composable into per-sweep mixes with `AlgorithmCycle` — with random, sequential, checkerboard, and graph-colored site-selection schemes
- **Geometry:** arbitrary lattices built from [LatticeUtilities.jl](https://github.com/SmoQySuite/LatticeUtilities.jl) unit cells, lattices, and bonds. Built-in functionality for coloring lattices.
- **Measurements:** energy, specific heat, magnetization, susceptibility, Binder cumulant, correlation functions, and structure factors, with binning, jackknife error estimation, and autocorrelation analysis
- **Drivers:** single-temperature runs, temperature sweeps with optional simulated annealing, and parallel tempering (replica exchange); independent runs and replicas parallelize over threads, with autocorrelation-based autotuning of the measurement spacing and bin size
- **Exact references:** exact thermal averages of small Ising systems by enumeration (`enumerate_Ts`) and of periodic chains of all four models by transfer matrix (`transfer_matrix_Ts`), in the same format as a temperature sweep, for checking Monte Carlo results
- **Reproducibility:** every run derives from a single recorded seed and is bit-identical for any thread count; results saved as CSV

## Installation

To install [UnitCellMC.jl](https://github.com/swestastic/UnitCellMC.jl),
simply open the Julia REPL and run the command

```julia
julia> ]
pkg> add UnitCellMC
```

or equivalently via `Pkg` do

```julia
julia> using Pkg; Pkg.add("UnitCellMC")
```

## Usage

The main user-facing API is exported — `using UnitCellMC` brings `Geometry`, the models and algorithms, `initialize_state`, `SimulationParameters`, `MeasurementContainer`, the simulation drivers (`run_simulation`, `sweep_Ts`, `tempering_sweep`, ...), `analyze`, and the save functions into scope. Lattice types (`UnitCell`, `Lattice`, `Bond`) come from [LatticeUtilities.jl](https://github.com/SmoQySuite/LatticeUtilities.jl) and must be loaded separately.

See `examples/` for runnable 1D Ising chain and 2D square-lattice Ising/XY/clock simulations, including temperature sweeps, proposal-scheme comparisons, mixed-algorithm cycles, and parallel tempering.
