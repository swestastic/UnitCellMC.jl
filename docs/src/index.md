# UnitCellMC.jl

Monte Carlo simulations of classical lattice models on arbitrary
lattice geometries.

## Overview

UnitCellMC.jl provides a flexible framework for simulating classical
lattice models. It supports the Ising, XY, q-state clock, and
Heisenberg models with local-update (Metropolis, Glauber, heatbath,
overrelaxation) and cluster (Wolff, Swendsen-Wang) algorithms.

The geometry of the system is separated from the physical model, so the
same simulation framework works on any lattice.

For a guided walkthrough, see the [Getting Started](@ref) page or one
of the tutorials; to add your own model, algorithm, or measurement, see
[Extending UnitCellMC](@ref); standalone scripts live in the
[`examples/`](https://github.com/swestastic/UnitCellMC.jl/tree/main/examples) directory.

## Acknowledgements

This package makes use of [LatticeUtilities.jl](https://github.com/SmoQySuite/LatticeUtilities.jl), and takes some design inspiration from [SmoQyDQMC.jl](https://github.com/SmoQySuite/SmoQyDQMC.jl).
