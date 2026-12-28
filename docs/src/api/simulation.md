# Simulation

```@meta
CollapsedDocStrings = true
```

## Parameters

```@docs
UnitCellMC.SimulationParameters
```

## Drivers

```@docs
UnitCellMC.MC_Sweep!
UnitCellMC.run_simulation
UnitCellMC.validate_run
UnitCellMC.sweep_Ts
UnitCellMC.tempering_sweep
UnitCellMC.ParallelTemperingResult
UnitCellMC.geometric_ladder
UnitCellMC.swap_pass!
UnitCellMC.SwapStats
UnitCellMC.TemperingEnsemble
UnitCellMC._tempering_round!
UnitCellMC.merge_containers
UnitCellMC.autotune_binning
```

## Exact enumeration

```@docs
UnitCellMC.enumerate_Ts
UnitCellMC.enumerate_states
UnitCellMC.ExactEnsemble
UnitCellMC.LevelIndexer
UnitCellMC.LevelTable
UnitCellMC._enumerate_block
```

## Transfer matrix

```@docs
UnitCellMC.transfer_matrix_Ts
UnitCellMC.transfer_matrix
UnitCellMC.validate_chain
UnitCellMC.ChainSpectrum
UnitCellMC.chain_spectrum
UnitCellMC.bessel_ratios
UnitCellMC._chain_averages
```

## Reproducibility

```@docs
UnitCellMC.set_global_seed!
UnitCellMC.global_seed
UnitCellMC.GLOBAL_SEED
UnitCellMC.recorded_seed
```
