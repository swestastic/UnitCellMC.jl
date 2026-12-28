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

## Reproducibility

```@docs
UnitCellMC.set_global_seed!
UnitCellMC.global_seed
UnitCellMC.GLOBAL_SEED
UnitCellMC.recorded_seed
```
