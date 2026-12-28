module UnitCellMC

using LatticeUtilities
using Random
using Statistics

include("Core.jl")
include("Geometry/Geometry.jl")
include("State/State.jl")
include("Algorithms/Algorithms.jl")
include("Models/Models.jl")
# Fused model/algorithm fast paths (algorithm mechanics that name concrete
# model types) come after the models they specialize.
include("Algorithms/FastPaths.jl")
include("State/Initialization.jl")
include("Measurements/Measurements.jl")
include("Simulation/Simulation.jl")
include("IO/IO.jl")

export Geometry, initialize_state
export IsingModel, XYModel, ClockModel, HeisenbergModel
export MetropolisAlgorithm, GlauberAlgorithm, HeatbathAlgorithm, OverrelaxationAlgorithm
export WolffAlgorithm, SwendsenWangAlgorithm
export AlgorithmCycle
export RandomProposal, SequentialProposal, CheckerboardProposal, ColoredProposal
export SimulationParameters, MeasurementContainer
export MC_Sweep!, run_simulation, sweep_Ts, merge_containers, analyze, autotune_binning
export tempering_sweep, ParallelTemperingResult, geometric_ladder
export enumerate_Ts, enumerate_states, ExactEnsemble
export transfer_matrix_Ts, transfer_matrix
export set_global_seed!, global_seed
export save_results, save_sweep_results, save_tempering_results
export available_measurements, available_diagnostics
export AutocorrelationResult, autocorrelation, autocorrelation_function
export integrated_autocorrelation_time, tau_lower_bound, recommended_binning
export ReweightingResult, reweight

end