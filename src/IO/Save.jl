using CSV
using DataFrames

"""
    algorithm_label(algorithm)

Return the string identifying `algorithm` in results directory names: its
type name, with a non-default proposal scheme appended for local-update
algorithms (e.g. `"MetropolisAlgorithm-SequentialProposal"`,
`"MetropolisAlgorithm-ColoredProposal3"`), so that runs comparing
site-selection schemes do not overwrite each other. The default
[`RandomProposal`](@ref) keeps the bare type name.

The scheme is read through the generic [`proposal_scheme`](@ref) accessor and
rendered by [`proposal_label`](@ref), so custom algorithms and schemes are
labeled without this function naming their types.

For an [`AlgorithmCycle`](@ref) the label joins the entries' labels with
`"+"`, prefixing each with its sweep count when greater than one (e.g.
`"WolffAlgorithm+MetropolisAlgorithm"`,
`"HeatbathAlgorithm+3xOverrelaxationAlgorithm"`).
"""
function algorithm_label(algorithm)
    scheme = proposal_scheme(algorithm)
    scheme === nothing && return string(nameof(typeof(algorithm)))
    return string(nameof(typeof(algorithm)), proposal_label(scheme))
end

function algorithm_label(cycle::AlgorithmCycle)
    labels = map(zip(cycle.algorithms, cycle.counts)) do (algorithm, count)
        label = algorithm_label(algorithm)
        count == 1 ? label : string(count, "x", label)
    end
    return join(labels, "+")
end

"""
    results_dirname(model, algorithm, geometry, T; root = "results")

Construct the output directory path for a single-temperature run, encoding
the model type, algorithm type, system size, a [`geometry_tag`](@ref) of the
geometry's connectivity, and temperature `T` into the directory name. The tag
distinguishes geometries that share a size (e.g. square and triangular
lattices with the same `L`), so their results never share a directory.

# Arguments

- `model`: The model instance being simulated (only its type name is used).
- `algorithm`: The algorithm instance being used (see
  [`algorithm_label`](@ref)).
- `geometry`: The lattice geometry; the system size is read from
  `geometry.lattice.L` (joined component-wise with `"x"`, e.g. `(4, 4)` →
  `"4x4"`) and the connectivity tag from [`geometry_tag`](@ref).
- `T`: Temperature, formatted with `repr` (shortest lossless round-trip) for
  the directory name, so distinct values never share a directory.
- `root`: Base directory under which the run directory is created.

# Returns

The path `root/ModelName_AlgorithmName_LWxH_g<tag>_tempT`, without creating
it.
"""
function results_dirname(model, algorithm, geometry, T; root::AbstractString = "results")
    model_name = string(nameof(typeof(model)))
    alg_name   = algorithm_label(algorithm)
    L_str      = join(geometry.lattice.L, "x")
    T_str      = repr(T)
    return joinpath(root, "$(model_name)_$(alg_name)_L$(L_str)_g$(geometry_tag(geometry))_temp$(T_str)")
end

"""
    save_metadata(dir, model, algorithm, L, T, parameters; seed = global_seed())

Write a `metadata.txt` file in `dir` recording the model, algorithm, system
size, temperature, and simulation `parameters` used for a single run, plus
the RNG `seed` and Julia version needed to recreate it.

# Arguments

- `dir`: Directory to write `metadata.txt` into (must already exist).
- `model`: The model instance, written via its `show` representation.
- `algorithm`: The algorithm instance, written via its `show` representation.
- `L`: System size.
- `T`: Temperature.
- `parameters`: Simulation parameters (e.g. a `SimulationParameters`), written
  via its `show` representation.
- `seed`: RNG seed of the run; defaults to the seed set with
  [`set_global_seed!`](@ref). Written as `unknown` when `nothing`.
"""
function save_metadata(dir, model, algorithm, L, T, parameters; seed = global_seed())
    open(joinpath(dir, "metadata.txt"), "w") do io
        println(io, "model = ", model)
        println(io, "algorithm = ", algorithm)
        println(io, "L = ", L)
        println(io, "temperature = ", T)
        println(io, "parameters = ", parameters)
        write_reproducibility_metadata(io, seed)
    end
    return nothing
end

"""
    write_reproducibility_metadata(io, seed)

Write the `seed = ...` (or `seed = unknown`) and `julia_version = ...` lines
of `metadata.txt`. The Julia version is recorded because the random streams
produced from a seed may change between Julia releases.
"""
function write_reproducibility_metadata(io, seed)
    println(io, "seed = ", something(seed, "unknown"))
    println(io, "julia_version = ", VERSION)
    return nothing
end

"""
    measurement_rows(results)

Flatten the scalar-valued entries of `results` into parallel vectors of
observable names, values, and errors, suitable for building a `DataFrame`.

Both `results.primary` (a collection of `(average, error)` pairs keyed by
name) and `results.derived` (a `NamedTuple`-like collection of derived
quantities, some paired with a `*_err` sibling) are scanned. Only scalar
(`Real`) entries are included; vector-, matrix-, or struct-valued entries
(e.g. `:correlation`, `:structure_factor`, `:magnetization_per_orbital`,
`correlation_classes`) are skipped, since those are handled separately by
[`correlation_rows`](@ref), [`structure_factor_rows`](@ref), and
[`magnetization_per_orbital_rows`](@ref). A derived value with no matching
`*_err` property gets `missing` for its error. Primary entries are emitted in
sorted name order (`primary` is a `Dict`, whose iteration order varies
between sessions), so the CSV output is deterministic.

# Returns

A `(names, values, errors)` tuple of equal-length vectors:
- `names::Vector{String}`: Observable names.
- `values::Vector{Float64}`: Observable values.
- `errors::Vector{Union{Float64,Missing}}`: Corresponding errors, or `missing`.
"""
function measurement_rows(results)
    names  = String[]
    values = Float64[]
    errors = Union{Float64,Missing}[]

    for name in sort!(collect(keys(results.primary)))
        avg, err = results.primary[name]
        avg isa Real || continue   # vector-valued (e.g. :correlation) handled by correlation_rows
        push!(names, string(name))
        push!(values, avg)
        push!(errors, err)
    end

    derived = results.derived
    for name in propertynames(derived)
        value = getproperty(derived, name)
        value isa Real || continue   # skips vectors (correlation_connected) and structs (correlation_classes)

        name_str = string(name)
        endswith(name_str, "_err") && continue   # picked up below alongside its paired value

        err_name = Symbol(name_str * "_err")
        err = hasproperty(derived, err_name) ? getproperty(derived, err_name) : missing

        push!(names, name_str)
        push!(values, value)
        push!(errors, err)
    end

    return names, values, errors
end

"""
    correlation_rows(results)

Build a `DataFrame` of per-displacement-class correlation data from
`results`, or return `nothing` if `results` has no `correlation_classes`.

Each row corresponds to one displacement class (see
[`build_displacement_classes`](@ref)) and records its displacement
components, orbital pair, and raw correlation value/error. When `results`
also has the connected correlation (from the `:connected_correlation`
measurement), its value/error are included as two further columns.

# Arguments

- `results`: A results object with `results.derived.correlation_classes`
  (a vector of class descriptors with `displacement` and `orbitals` fields)
  and `results.primary[:correlation]` (raw correlation `(values, errors)`),
  plus optionally `results.derived.correlation_connected` /
  `correlation_connected_err`.

# Returns

A `DataFrame` with columns `disp_1, ..., disp_D, orbital_i, orbital_j,
raw_value, raw_error` — plus `connected_value, connected_error` when the
connected correlation was measured — or `nothing` if `results` has no
correlation data.
"""
function correlation_rows(results)
    hasproperty(results.derived, :correlation_classes) || return nothing

    classes = results.derived.correlation_classes
    isempty(classes) && return nothing
    raw_avg, raw_err = results.primary[:correlation]

    D = length(first(classes).displacement)

    df = DataFrame()
    for k in 1:D
        df[!, Symbol("disp_$k")] = [c.displacement[k] for c in classes]
    end
    df.orbital_i = [c.orbitals[1] for c in classes]
    df.orbital_j = [c.orbitals[2] for c in classes]
    df.raw_value = raw_avg
    df.raw_error = raw_err
    if hasproperty(results.derived, :correlation_connected)
        df.connected_value = results.derived.correlation_connected
        df.connected_error = results.derived.correlation_connected_err
    end

    return df
end

"""
    structure_factor_rows(results)

Build a `DataFrame` of structure-factor data from `results`, or return
`nothing` if `results` has no `structure_factor_classes` (i.e. the
`:structure_factor` measurement was not requested).

Each row corresponds to one [`StructureFactorClass`](@ref): an orbital pair
and a momentum on the finite-lattice grid (see
[`build_momentum_classes`](@ref)).

# Arguments

- `results`: A results object with `results.derived.structure_factor_classes`
  and `results.primary[:structure_factor]` (complex `(values, errors)`, as
  returned by [`analyze`](@ref)).

# Returns

A `DataFrame` with columns `k_index_1, ..., k_index_D` (integer grid
location), `k_1, ..., k_D` (Cartesian momentum), `orbital_i`, `orbital_j`,
`real_value`, `real_error`, `imag_value`, `imag_error`, or `nothing` if
`results` has no structure-factor data.
"""
function structure_factor_rows(results)
    hasproperty(results.derived, :structure_factor_classes) || return nothing

    classes = results.derived.structure_factor_classes
    isempty(classes) && return nothing
    avg, err = results.primary[:structure_factor]

    D = length(first(classes).momentum_index)

    df = DataFrame()
    for d in 1:D
        df[!, Symbol("k_index_$d")] = [c.momentum_index[d] for c in classes]
    end
    for d in 1:D
        df[!, Symbol("k_$d")] = [c.momentum[d] for c in classes]
    end
    df.orbital_i  = [c.orbitals[1] for c in classes]
    df.orbital_j  = [c.orbitals[2] for c in classes]
    df.real_value = real.(avg)
    df.real_error = real.(err)
    df.imag_value = imag.(avg)
    df.imag_error = imag.(err)

    return df
end

# Single-frame counterpart of `_write_sweep_csv`'s contract: results without
# this data must not leave an earlier run's file behind in `dir`.
function _write_or_remove(dir, filename, df)
    path = joinpath(dir, filename)
    if df === nothing
        isfile(path) && rm(path)
    else
        CSV.write(path, df)
    end
    return nothing
end

"""
    save_measurements(dir, results)

Write `results`'s scalar observables (via [`measurement_rows`](@ref)) to
`dir/measurement_results.csv`, with columns `observable`, `value`, `error`.
"""
function save_measurements(dir, results)
    names, values, errors = measurement_rows(results)
    df = DataFrame(observable = names, value = values, error = errors)
    CSV.write(joinpath(dir, "measurement_results.csv"), df)
    return nothing
end

"""
    save_correlations(dir, results)

Write `results`'s per-displacement-class correlation data (via
[`correlation_rows`](@ref)) to `dir/correlation_results.csv`. If `results`
has no correlation data, no file is written and a stale one from an earlier
save into `dir` is removed.
"""
function save_correlations(dir, results)
    return _write_or_remove(dir, "correlation_results.csv", correlation_rows(results))
end

"""
    save_structure_factor(dir, results)

Write `results`'s structure-factor data (via [`structure_factor_rows`](@ref))
to `dir/structure_factor_results.csv`. If `results` has no structure-factor
data, no file is written and a stale one from an earlier save into `dir` is
removed.
"""
function save_structure_factor(dir, results)
    return _write_or_remove(dir, "structure_factor_results.csv", structure_factor_rows(results))
end

"""
    magnetization_per_orbital_rows(results)

Build a `DataFrame` of per-orbital magnetization data from `results`, or
return `nothing` if `results` has no `:magnetization_per_orbital` data (i.e.
the measurement was not requested, directly or via `:connected_correlation`).

Each row is one (orbital, operator-component) entry of the per-orbital
magnetization matrix (see [`magnetization_per_orbital_entry`](@ref)): the
matrix's `(α, o)` entry is component `α` of the local operator averaged over
the sites of orbital `o`. The matrix shape alone determines the labels, so no
class labels are needed (unlike [`correlation_rows`](@ref)).

# Returns

A `DataFrame` with columns `orbital`, `component`, `value`, `error` (orbital
index outermost), or `nothing` if `results` has no per-orbital magnetization
data.
"""
function magnetization_per_orbital_rows(results)
    haskey(results.primary, :magnetization_per_orbital) || return nothing

    avg, err = results.primary[:magnetization_per_orbital]
    n_comp, n_orb = size(avg)

    df = DataFrame()
    df.orbital   = [o for o in 1:n_orb for _ in 1:n_comp]
    df.component = [α for o in 1:n_orb for α in 1:n_comp]
    df.value     = [avg[α, o] for o in 1:n_orb for α in 1:n_comp]
    df.error     = [err[α, o] for o in 1:n_orb for α in 1:n_comp]

    return df
end

"""
    save_magnetization_per_orbital(dir, results)

Write `results`'s per-orbital magnetization data (via
[`magnetization_per_orbital_rows`](@ref)) to
`dir/magnetization_per_orbital_results.csv`. If `results` has no such data,
no file is written and a stale one from an earlier save into `dir` is
removed.
"""
function save_magnetization_per_orbital(dir, results)
    return _write_or_remove(
        dir, "magnetization_per_orbital_results.csv", magnetization_per_orbital_rows(results))
end

"""
    autocorrelation_rows(results)

Build a `DataFrame` of integrated autocorrelation times from
`results.autocorrelation` (as produced by [`analyze`](@ref)), one row per
observable sorted by name, or return `nothing` if `results` has no
autocorrelation data.

Columns: `observable`, `tau`, `tau_err`, `window`, `n_samples`, `status`.
`tau` is in units of measurements (`n_unmeasured + 1` sweeps) and is `NaN`
unless `status` is `"resolved"` or `"anticorrelated"`; see
[`AutocorrelationResult`](@ref).
"""
function autocorrelation_rows(results)
    hasproperty(results, :autocorrelation) || return nothing
    ac = results.autocorrelation
    isempty(ac) && return nothing
    names = sort!(collect(keys(ac)))
    return DataFrame(
        observable = string.(names),
        tau        = [ac[name].tau for name in names],
        tau_err    = [ac[name].tau_err for name in names],
        window     = [ac[name].window for name in names],
        n_samples  = [ac[name].n for name in names],
        status     = [string(ac[name].status) for name in names],
    )
end

"""
    save_autocorrelation(dir, results)

Write `results`'s integrated autocorrelation times (via
[`autocorrelation_rows`](@ref)) to `dir/autocorrelation_results.csv`. If
`results` has no autocorrelation data, no file is written and a stale one
from an earlier save into `dir` is removed.
"""
function save_autocorrelation(dir, results)
    return _write_or_remove(dir, "autocorrelation_results.csv", autocorrelation_rows(results))
end

"""
    save_results(model, algorithm, geometry, T, results, parameters;
        root = "results", seed = global_seed())

Save all output for a single-temperature run, combining
[`results_dirname`](@ref), [`save_metadata`](@ref),
[`save_measurements`](@ref), [`save_correlations`](@ref),
[`save_structure_factor`](@ref), [`save_magnetization_per_orbital`](@ref),
and [`save_autocorrelation`](@ref) into one call. Optional-data files the
new results lack are removed, so re-running into a directory that held a
richer run never leaves stale files behind.

# Arguments

- `model`, `algorithm`, `geometry`, `T`: Identify the run; the system size is
  read from `geometry.lattice.L` to name the directory and record the
  metadata.
- `results`: The measurement results to save.
- `parameters`: Simulation parameters recorded in the metadata.
- `root`: Base directory under which the run directory is created.
- `seed`: RNG seed recorded in the metadata (see [`save_metadata`](@ref)).

# Returns

The path to the created run directory.
"""
function save_results(
    model, algorithm, geometry, T, results, parameters;
    root::AbstractString = "results", seed = global_seed()
)
    L = geometry.lattice.L
    dir = results_dirname(model, algorithm, geometry, T; root = root)
    mkpath(dir)
    save_metadata(dir, model, algorithm, L, T, parameters; seed = seed)
    save_measurements(dir, results)
    save_correlations(dir, results)
    save_structure_factor(dir, results)
    save_magnetization_per_orbital(dir, results)
    save_autocorrelation(dir, results)
    return dir
end

"""
    sweep_dirname(model, algorithm, geometry; root = "results")

Construct the output directory path for a temperature sweep (multiple
temperatures saved together), encoding the model type, algorithm type,
system size, and a [`geometry_tag`](@ref) of the geometry's connectivity
into the directory name. The tag distinguishes geometries that share a size
(e.g. square and triangular lattices with the same `L`), so their results
never share a directory.

# Arguments

- `model`: The model instance being simulated (only its type name is used).
- `algorithm`: The algorithm instance being used (see
  [`algorithm_label`](@ref)).
- `geometry`: The lattice geometry; the system size is read from
  `geometry.lattice.L` (joined component-wise with `"x"`) and the
  connectivity tag from [`geometry_tag`](@ref).
- `root`: Base directory under which the sweep directory is created.

# Returns

The path `root/ModelName_AlgorithmName_LWxH_g<tag>_sweep`, without creating
it.
"""
function sweep_dirname(model, algorithm, geometry; root::AbstractString = "results")
    model_name = string(nameof(typeof(model)))
    alg_name   = algorithm_label(algorithm)
    L_str      = join(geometry.lattice.L, "x")
    return joinpath(root, "$(model_name)_$(alg_name)_L$(L_str)_g$(geometry_tag(geometry))_sweep")
end

"""
    save_sweep_metadata(dir, model, algorithm, L, Ts, n_thermalization, n_measurements, n_unmeasured, n_bins;
        seed = global_seed(), n_runs = nothing, simulated_annealing = nothing,
        measurements = nothing, diagnostics = nothing, time_series = nothing)

Write a `metadata.txt` file in `dir` recording the model, algorithm, system
size, the full list of temperatures `Ts`, the sweep's simulation parameters
and run configuration, and the RNG `seed` and Julia version needed to
recreate it.

# Arguments

- `dir`: Directory to write `metadata.txt` into (must already exist).
- `model`: The model instance, written via its `show` representation.
- `algorithm`: The algorithm instance, written via its `show` representation.
- `L`: System size.
- `Ts`: The temperatures included in the sweep.
- `n_thermalization`, `n_measurements`, `n_unmeasured`, `n_bins`: Sweep
  simulation parameters, recorded as-is.
- `seed`: RNG seed of the sweep; defaults to the seed set with
  [`set_global_seed!`](@ref). Written as `unknown` when `nothing`.
- `n_runs`: Number of independent runs per temperature; written as `unknown`
  when `nothing`.
- `simulated_annealing`: Whether runs carried their state between
  temperatures; written as `unknown` when `nothing`.
- `measurements`: The optional measurements enabled in each container;
  written as `unknown` when `nothing`.
- `diagnostics`: The algorithm diagnostics recorded per sweep; written as
  `unknown` when `nothing`.
- `time_series`: The time-series recording option; written as `unknown` when
  `nothing`.
"""
function save_sweep_metadata(
    dir, model, algorithm, L, Ts, n_thermalization, n_measurements, n_unmeasured, n_bins;
    seed = global_seed(),
    n_runs = nothing,
    simulated_annealing = nothing,
    measurements = nothing,
    diagnostics = nothing,
    time_series = nothing,
)
    open(joinpath(dir, "metadata.txt"), "w") do io
        println(io, "model = ", model)
        println(io, "algorithm = ", algorithm)
        println(io, "L = ", L)
        println(io, "temperatures = ", Ts)
        println(io, "n_thermalization = ", n_thermalization)
        println(io, "n_measurements = ", n_measurements)
        println(io, "n_unmeasured = ", n_unmeasured)
        println(io, "n_bins = ", n_bins)
        println(io, "n_runs = ", something(n_runs, "unknown"))
        println(io, "simulated_annealing = ", something(simulated_annealing, "unknown"))
        println(io, "measurements = ", something(measurements, "unknown"))
        println(io, "diagnostics = ", something(diagnostics, "unknown"))
        println(io, "time_series = ", something(time_series, "unknown"))
        write_reproducibility_metadata(io, seed)
    end
    return nothing
end

"""
    _write_sweep_csv(dir, filename, rows_fn, Ts, sweep_results)

Build and write one per-temperature output file of a temperature sweep:
`rows_fn(results)` produces each temperature's `DataFrame` (or `nothing` when
that temperature has no such data), a leading `temperature` column is added,
and the concatenated frame is written to `dir/filename`. If no temperature
produced rows, the file is not written — and a stale file from an earlier run
is removed, so the directory never mixes data from different `measurements`
sets.

# Returns

`nothing`.
"""
function _write_sweep_csv(dir, filename, rows_fn, Ts, sweep_results)
    dfs = map(zip(Ts, sweep_results)) do (T, results)
        results === nothing && return nothing
        df = rows_fn(results)
        df === nothing && return nothing
        insertcols!(df, 1, :temperature => T)
        return df
    end
    filter!(!isnothing, dfs)
    path = joinpath(dir, filename)
    if isempty(dfs)
        isfile(path) && rm(path)
    else
        CSV.write(path, reduce(vcat, dfs))
    end
    return nothing
end

# Adapts `measurement_rows` (a tuple of vectors) to the `_write_sweep_csv`
# `rows_fn` shape (a `DataFrame` or `nothing`).
function _measurement_frame(results)
    names, values, errors = measurement_rows(results)
    isempty(names) && return nothing
    return DataFrame(observable = names, value = values, error = errors)
end

"""
    save_sweep_results(sweep_results, Ts, model, algorithm, geometry,
                        n_thermalization, n_measurements, n_unmeasured, n_bins;
                        root = "results", seed = global_seed(), n_runs = nothing,
                        simulated_annealing = nothing, measurements = nothing,
                        diagnostics = nothing, time_series = nothing)

Save the combined output of a temperature sweep into a single directory:
`measurement_results.csv`, `correlation_results.csv`,
`structure_factor_results.csv`, `magnetization_per_orbital_results.csv`, and
`autocorrelation_results.csv`, each
spanning all temperatures with a leading `temperature` column, plus sweep
metadata.

`sweep_results[i]` must correspond to `Ts[i]`; per-temperature rows are built
with [`measurement_rows`](@ref), [`correlation_rows`](@ref),
[`structure_factor_rows`](@ref), [`magnetization_per_orbital_rows`](@ref), and
[`autocorrelation_rows`](@ref) and concatenated across all temperatures.
Temperatures with no correlation (structure-factor, autocorrelation) data are simply
omitted from the corresponding file; if none have such data, that file is not
written at all, and a stale file from an earlier save into the same directory
is removed (an empty sweep therefore only writes metadata and cleans up stale
files). Autocorrelation times are in units of measurements, i.e.
`n_unmeasured + 1` sweeps.

# Arguments

- `sweep_results`: Results for each temperature, same length and order as `Ts`.
- `Ts`: Temperatures included in the sweep.
- `model`, `algorithm`, `geometry`: Identify the run; the system size is read
  from `geometry.lattice.L` to name the directory and record the metadata.
- `n_thermalization`, `n_measurements`, `n_unmeasured`, `n_bins`: Sweep
  simulation parameters, recorded in the metadata.
- `root`: Base directory under which the sweep directory is created.
- `seed`: RNG seed recorded in the metadata (see [`save_sweep_metadata`](@ref)).
- `n_runs`, `simulated_annealing`, `measurements`, `diagnostics`,
  `time_series`: The sweep's run configuration, recorded in the metadata
  (`unknown` for each if omitted). [`sweep_Ts`](@ref) passes them
  automatically.

# Throws

`ArgumentError` if `sweep_results` and `Ts` have different lengths.

# Returns

The path to the created sweep directory.
"""
function save_sweep_results(
    sweep_results, Ts, model, algorithm, geometry,
    n_thermalization, n_measurements, n_unmeasured, n_bins;
    root::AbstractString = "results",
    seed = global_seed(),
    n_runs = nothing,
    simulated_annealing = nothing,
    measurements = nothing,
    diagnostics = nothing,
    time_series = nothing,
)
    L = geometry.lattice.L
    length(sweep_results) == length(Ts) ||
        throw(ArgumentError("sweep_results ($(length(sweep_results))) and Ts ($(length(Ts))) must have the same length"))

    dir = sweep_dirname(model, algorithm, geometry; root = root)
    mkpath(dir)
    save_sweep_metadata(dir, model, algorithm, L, Ts, n_thermalization, n_measurements, n_unmeasured, n_bins;
        seed = seed, n_runs = n_runs, simulated_annealing = simulated_annealing,
        measurements = measurements, diagnostics = diagnostics, time_series = time_series)

    _write_sweep_csv(dir, "measurement_results.csv", _measurement_frame, Ts, sweep_results)
    _write_sweep_csv(dir, "correlation_results.csv", correlation_rows, Ts, sweep_results)
    _write_sweep_csv(dir, "structure_factor_results.csv", structure_factor_rows, Ts, sweep_results)
    _write_sweep_csv(dir, "magnetization_per_orbital_results.csv", magnetization_per_orbital_rows, Ts, sweep_results)
    _write_sweep_csv(dir, "autocorrelation_results.csv", autocorrelation_rows, Ts, sweep_results)

    return dir
end

"""
    tempering_dirname(model, algorithm, geometry; root = "results")

Construct the output directory path for a [`tempering_sweep`](@ref) run,
encoding the model type, algorithm type, system size, and a
[`geometry_tag`](@ref) of the geometry's connectivity into the directory
name.

# Arguments

- `model`: The model instance being simulated (only its type name is used).
- `algorithm`: The per-replica update algorithm (see [`algorithm_label`](@ref)).
- `geometry`: The lattice geometry; the system size is read from
  `geometry.lattice.L` (joined component-wise with `"x"`) and the
  connectivity tag from [`geometry_tag`](@ref).
- `root`: Base directory under which the sweep directory is created.

# Returns

The path `root/ModelName_AlgorithmName_LWxH_g<tag>_tempering`, without
creating it.
"""
function tempering_dirname(model, algorithm, geometry; root::AbstractString = "results")
    model_name = string(nameof(typeof(model)))
    alg_name   = algorithm_label(algorithm)
    L_str      = join(geometry.lattice.L, "x")
    return joinpath(root, "$(model_name)_$(alg_name)_L$(L_str)_g$(geometry_tag(geometry))_tempering")
end

"""
    save_tempering_results(result, model, algorithm, geometry,
        n_thermalization, n_measurements, n_unmeasured, n_bins;
        root = "results", seed = global_seed(), swap_every = nothing,
        measurements = nothing, diagnostics = nothing, time_series = nothing)

Save the output of a [`tempering_sweep`](@ref): the per-temperature files of
[`save_sweep_results`](@ref) (`measurement_results.csv`,
`correlation_results.csv`, `structure_factor_results.csv`,
`magnetization_per_orbital_results.csv`, and `autocorrelation_results.csv`,
each spanning all temperatures with a leading `temperature` column), plus
`swap_acceptance.csv` (columns `T_low`, `T_high`, `attempts`, `accepts`,
`acceptance`, one row per adjacent temperature pair) and sweep metadata with
a trailing `swap_every` line.

# Arguments

- `result`: The [`ParallelTemperingResult`](@ref) to save.
- `model`, `algorithm`, `geometry`: Identify the run; the system size is
  read from `geometry.lattice.L` to name the directory and record the
  metadata.
- `n_thermalization`, `n_measurements`, `n_unmeasured`, `n_bins`: The
  sweep's simulation parameters, recorded in the metadata.
- `root`: Base directory under which the sweep directory is created.
- `seed`: RNG seed recorded in the metadata (see [`save_sweep_metadata`](@ref)).
- `swap_every`, `measurements`, `diagnostics`, `time_series`: The sweep's
  run configuration, recorded in the metadata (`unknown` for each if
  omitted). [`tempering_sweep`](@ref) passes them automatically.

# Returns

The path to the created sweep directory (see [`tempering_dirname`](@ref)).
"""
function save_tempering_results(
    result::ParallelTemperingResult, model, algorithm, geometry,
    n_thermalization, n_measurements, n_unmeasured, n_bins;
    root::AbstractString = "results",
    seed = global_seed(),
    swap_every = nothing,
    measurements = nothing,
    diagnostics = nothing,
    time_series = nothing,
)
    Ts = result.temperatures
    L = geometry.lattice.L
    dir = tempering_dirname(model, algorithm, geometry; root = root)
    mkpath(dir)
    save_sweep_metadata(dir, model, algorithm, L, Ts, n_thermalization, n_measurements, n_unmeasured, n_bins;
        seed = seed, measurements = measurements, diagnostics = diagnostics, time_series = time_series)
    open(joinpath(dir, "metadata.txt"), "a") do io
        println(io, "swap_every = ", something(swap_every, "unknown"))
    end

    _write_sweep_csv(dir, "measurement_results.csv", _measurement_frame, Ts, result.results)
    _write_sweep_csv(dir, "correlation_results.csv", correlation_rows, Ts, result.results)
    _write_sweep_csv(dir, "structure_factor_results.csv", structure_factor_rows, Ts, result.results)
    _write_sweep_csv(dir, "magnetization_per_orbital_results.csv", magnetization_per_orbital_rows, Ts, result.results)
    _write_sweep_csv(dir, "autocorrelation_results.csv", autocorrelation_rows, Ts, result.results)

    swap_df = DataFrame(
        T_low = Ts[1:(end - 1)],
        T_high = Ts[2:end],
        attempts = result.swap_attempts,
        accepts = result.swap_accepts,
        acceptance = result.swap_acceptance,
    )
    CSV.write(joinpath(dir, "swap_acceptance.csv"), swap_df)

    return dir
end

"""
    enumeration_dirname(model, geometry; root = "results")

Construct the output directory path for an [`enumerate_Ts`](@ref) run,
encoding the model type, system size, and a [`geometry_tag`](@ref) of the
geometry's connectivity into the directory name. `ExactEnumeration` takes the
place of the algorithm label, so exact results sit next to the Monte Carlo
sweeps of the same system (see [`sweep_dirname`](@ref)).

# Arguments

- `model`: The model instance being enumerated (only its type name is used).
- `geometry`: The lattice geometry; the system size is read from
  `geometry.lattice.L` (joined component-wise with `"x"`) and the
  connectivity tag from [`geometry_tag`](@ref).
- `root`: Base directory under which the directory is created.

# Returns

The path `root/ModelName_ExactEnumeration_LWxH_g<tag>_sweep`, without creating
it.
"""
function enumeration_dirname(model, geometry; root::AbstractString = "results")
    model_name = string(nameof(typeof(model)))
    L_str      = join(geometry.lattice.L, "x")
    return joinpath(root, "$(model_name)_ExactEnumeration_L$(L_str)_g$(geometry_tag(geometry))_sweep")
end

"""
    save_enumeration_metadata(dir, model, geometry, Ts; measurements = nothing)

Write a `metadata.txt` file in `dir` recording the model, system size, number
of enumerated configurations, temperatures, and Julia version of an
[`enumerate_Ts`](@ref) run. No seed is recorded, since the results are
deterministic.

# Arguments

- `dir`: Directory to write `metadata.txt` into (must already exist).
- `model`: The model instance, written via its `show` representation.
- `geometry`: The lattice geometry, giving the system size.
- `Ts`: The temperatures evaluated.
- `measurements`: The optional measurements included; written as `unknown`
  when `nothing`.
"""
function save_enumeration_metadata(dir, model, geometry, Ts; measurements = nothing)
    open(joinpath(dir, "metadata.txt"), "w") do io
        println(io, "model = ", model)
        println(io, "method = exact enumeration")
        println(io, "L = ", geometry.lattice.L)
        println(io, "n_configurations = ", big(2)^geometry.n_sites)
        println(io, "temperatures = ", Ts)
        println(io, "measurements = ", something(measurements, "unknown"))
        println(io, "julia_version = ", VERSION)
    end
    return nothing
end

"""
    save_enumeration_results(results, Ts, model, geometry;
        root = "results", measurements = nothing)

Save the output of an [`enumerate_Ts`](@ref) run into a single directory, in
the format of [`save_sweep_results`](@ref): `measurement_results.csv`,
`correlation_results.csv`, `structure_factor_results.csv`, and
`magnetization_per_orbital_results.csv`, each spanning all temperatures with a
leading `temperature` column, plus metadata. The error columns are zero, and
no autocorrelation file is written. Files for measurements that `results` do
not contain are not written, and stale ones from an earlier save into the same
directory are removed.

# Arguments

- `results`: Results for each temperature, same length and order as `Ts`.
- `Ts`: Temperatures evaluated.
- `model`, `geometry`: Identify the run; they name the directory and are
  recorded in the metadata.
- `root`: Base directory under which the directory is created.
- `measurements`: The optional measurements included, recorded in the metadata
  (`unknown` if omitted). [`enumerate_Ts`](@ref) passes them automatically.

# Throws

`ArgumentError` if `results` and `Ts` have different lengths.

# Returns

The path to the created directory (see [`enumeration_dirname`](@ref)).
"""
function save_enumeration_results(
    results, Ts, model, geometry;
    root::AbstractString = "results",
    measurements = nothing,
)
    length(results) == length(Ts) ||
        throw(ArgumentError("results ($(length(results))) and Ts ($(length(Ts))) must have the same length"))

    dir = enumeration_dirname(model, geometry; root = root)
    mkpath(dir)
    save_enumeration_metadata(dir, model, geometry, Ts; measurements = measurements)

    _write_sweep_csv(dir, "measurement_results.csv", _measurement_frame, Ts, results)
    _write_sweep_csv(dir, "correlation_results.csv", correlation_rows, Ts, results)
    _write_sweep_csv(dir, "structure_factor_results.csv", structure_factor_rows, Ts, results)
    _write_sweep_csv(dir, "magnetization_per_orbital_results.csv", magnetization_per_orbital_rows, Ts, results)

    return dir
end

"""
    transfer_matrix_dirname(model, geometry; root = "results")

Construct the output directory path for a [`transfer_matrix_Ts`](@ref) run,
named like [`enumeration_dirname`](@ref) with `TransferMatrix` in place of
`ExactEnumeration`.

# Arguments

- `model`: The model instance being solved (only its type name is used).
- `geometry`: The lattice geometry, giving the chain length and the
  [`geometry_tag`](@ref).
- `root`: Base directory under which the directory is created.

# Returns

The path `root/ModelName_TransferMatrix_LN_g<tag>_sweep`, without creating it.
"""
function transfer_matrix_dirname(model, geometry; root::AbstractString = "results")
    model_name = string(nameof(typeof(model)))
    L_str      = join(geometry.lattice.L, "x")
    return joinpath(root, "$(model_name)_TransferMatrix_L$(L_str)_g$(geometry_tag(geometry))_sweep")
end

"""
    save_transfer_matrix_metadata(dir, model, geometry, Ts; measurements = nothing)

Write a `metadata.txt` file in `dir` recording the model, system size,
temperatures, and Julia version of a [`transfer_matrix_Ts`](@ref) run. No seed
is recorded, since the results are deterministic.

# Arguments

- `dir`: Directory to write `metadata.txt` into (must already exist).
- `model`: The model instance, written via its `show` representation.
- `geometry`: The lattice geometry, giving the system size.
- `Ts`: The temperatures evaluated.
- `measurements`: The optional measurements included; written as `unknown`
  when `nothing`.
"""
function save_transfer_matrix_metadata(dir, model, geometry, Ts; measurements = nothing)
    open(joinpath(dir, "metadata.txt"), "w") do io
        println(io, "model = ", model)
        println(io, "method = transfer matrix")
        println(io, "L = ", geometry.lattice.L)
        println(io, "temperatures = ", Ts)
        println(io, "measurements = ", something(measurements, "unknown"))
        println(io, "julia_version = ", VERSION)
    end
    return nothing
end

"""
    save_transfer_matrix_results(results, Ts, model, geometry;
        root = "results", measurements = nothing)

Save the output of a [`transfer_matrix_Ts`](@ref) run into a single directory,
with the same files as [`save_enumeration_results`](@ref): the
[`save_sweep_results`](@ref) CSVs without the autocorrelation file, plus
metadata. The error columns are zero. Files for measurements that `results` do
not contain are not written, and stale ones from an earlier save into the same
directory are removed.

# Arguments

- `results`: Results for each temperature, same length and order as `Ts`.
- `Ts`: Temperatures evaluated.
- `model`, `geometry`: Identify the run; they name the directory and are
  recorded in the metadata.
- `root`: Base directory under which the directory is created.
- `measurements`: The optional measurements included, recorded in the metadata
  (`unknown` if omitted). [`transfer_matrix_Ts`](@ref) passes them
  automatically.

# Throws

`ArgumentError` if `results` and `Ts` have different lengths.

# Returns

The path to the created directory (see [`transfer_matrix_dirname`](@ref)).
"""
function save_transfer_matrix_results(
    results, Ts, model, geometry;
    root::AbstractString = "results",
    measurements = nothing,
)
    length(results) == length(Ts) ||
        throw(ArgumentError("results ($(length(results))) and Ts ($(length(Ts))) must have the same length"))

    dir = transfer_matrix_dirname(model, geometry; root = root)
    mkpath(dir)
    save_transfer_matrix_metadata(dir, model, geometry, Ts; measurements = measurements)

    _write_sweep_csv(dir, "measurement_results.csv", _measurement_frame, Ts, results)
    _write_sweep_csv(dir, "correlation_results.csv", correlation_rows, Ts, results)
    _write_sweep_csv(dir, "structure_factor_results.csv", structure_factor_rows, Ts, results)
    _write_sweep_csv(dir, "magnetization_per_orbital_results.csv", magnetization_per_orbital_rows, Ts, results)

    return dir
end
