"""
    ExactEnsemble{S<:NamedTuple}

Every configuration of a small system, reduced to its energy levels by
[`enumerate_states`](@ref). Exact thermal averages at any temperature follow
from [`analyze(ensemble, T)`](@ref) without enumerating again.

The configurations are grouped rather than stored: for each energy level the
ensemble holds the number of configurations in it and the sum of every raw
observable over them. The Boltzmann weight is constant within a level, so
nothing is lost for thermal averages, and the size of the ensemble follows
the number of levels instead of the `2^n_sites` configurations.

# Fields

- `energies::Vector{Float64}`: Total energy of each level, ascending. Levels
  are identified by integer bond and spin sums (see [`LevelIndexer`](@ref)),
  so two entries can share an energy when couplings or fields are
  commensurate.
- `degeneracies::Vector{Int}`: Number of configurations in each level; sums
  to `2^n_sites`.
- `sums::S`: For each raw observable name, a vector with the observable's sum
  over the configurations of each level (scalars, or arrays for observables
  such as `:correlation`).
- `derived::Vector{DerivedObservable}`: The derived quantities to compute from
  the exact averages.
- `n_sites::Int`: Number of sites of the enumerated system.
"""
struct ExactEnsemble{S<:NamedTuple}
    energies::Vector{Float64}
    degeneracies::Vector{Int}
    sums::S
    derived::Vector{DerivedObservable}
    n_sites::Int
end

function Base.show(io::IO, ensemble::ExactEnsemble)
    return print(io, "ExactEnsemble(", ensemble.n_sites, " sites, ",
        sum(ensemble.degeneracies), " configurations in ",
        length(ensemble.energies), " energy levels)")
end

"""
    LevelIndexer{K}

Maps Ising configurations to energy levels for [`enumerate_states`](@ref). A
level is identified by a key of `K` integers: one bond sum `Σ s_i s_j` for
each distinct nonzero coupling, followed by one spin sum `Σ s_i` for each
distinct nonzero field. The energy is a function of the key alone, and integer
keys make the grouping exact for any real couplings and fields.

Bond sums run over the neighbor table, which lists every bond from both
endpoints, so they count each bond twice; `coefficients` compensates with a
factor `0.5`.

# Fields

- `bond_groups::Vector{Int}`: Key entry of each bond template, `0` for a
  template with zero coupling.
- `site_groups::Vector{Int}`: Key entry of each site's field, `0` for a site
  with zero field.
- `coefficients::NTuple{K,Float64}`: The factors in
  `energy = -Σ_k coefficients[k] * key[k]`.
"""
struct LevelIndexer{K}
    bond_groups::Vector{Int}
    site_groups::Vector{Int}
    coefficients::NTuple{K,Float64}
end

function LevelIndexer(model::IsingModel, geometry::Geometry)
    J, h = couplings(model), fields(model)
    distinct_J = unique(filter(!iszero, J))
    distinct_h = unique(filter(!iszero, h))
    n_J = length(distinct_J)
    bond_groups = [iszero(x) ? 0 : findfirst(==(x), distinct_J) for x in J]
    orbital_groups = [iszero(x) ? 0 : n_J + findfirst(==(x), distinct_h) for x in h]
    site_groups = [orbital_groups[site_orbital(geometry, site)] for site in 1:geometry.n_sites]
    coefficients = (Float64.(0.5 .* distinct_J)..., Float64.(distinct_h)...)
    return LevelIndexer(bond_groups, site_groups, coefficients)
end

# Key of a configuration, summed from scratch.
function _level_key(indexer::LevelIndexer{K}, geometry, spins) where {K}
    key = zeros(Int, K)
    for site in 1:geometry.n_sites
        info = geometry.neighbor_table[site]
        for (template, neighbor) in zip(info.templates, info.neighbors)
            group = indexer.bond_groups[template]
            group == 0 || (key[group] += spins[site] * spins[neighbor])
        end
        group = indexer.site_groups[site]
        group == 0 || (key[group] += spins[site])
    end
    return NTuple{K,Int}(key)
end

# Key after flipping `site`, given the key and spins before the flip. Each
# bond is counted from both endpoints, so its contribution changes by -4 s_i s_j.
function _flipped_level_key(key, indexer::LevelIndexer, geometry, spins, site)
    s = spins[site]
    info = geometry.neighbor_table[site]
    for (template, neighbor) in zip(info.templates, info.neighbors)
        group = indexer.bond_groups[template]
        (group == 0 || neighbor == site) && continue
        key = Base.setindex(key, key[group] - 4 * s * spins[neighbor], group)
    end
    group = indexer.site_groups[site]
    group == 0 || (key = Base.setindex(key, key[group] - 2 * s, group))
    return key
end

function _level_energy(indexer::LevelIndexer{K}, key) where {K}
    energy = 0.0
    for k in 1:K
        energy -= indexer.coefficients[k] * key[k]
    end
    return energy
end

"""
    LevelTable{K, S<:Tuple}

The running per-level totals of an enumeration in progress (see
[`enumerate_states`](@ref)). Rows are in order of first encounter.

# Fields

- `rows::Dict{NTuple{K,Int},Int}`: Row of each level key met so far.
- `keys::Vector{NTuple{K,Int}}`: Level key of each row (see
  [`LevelIndexer`](@ref)).
- `degeneracies::Vector{Int}`: Configurations counted in each row.
- `sums::S`: One vector per observable, holding its running sum in each row.
"""
struct LevelTable{K, S<:Tuple}
    rows::Dict{NTuple{K,Int},Int}
    keys::Vector{NTuple{K,Int}}
    degeneracies::Vector{Int}
    sums::S
end

LevelTable(::LevelIndexer{K}, observables::Tuple) where {K} = LevelTable(
    Dict{NTuple{K,Int},Int}(), NTuple{K,Int}[], Int[],
    map(o -> typeof(o.zero())[], observables))

# Row of `key` in `table`, appending an empty one for a new level.
function _level_row!(table::LevelTable, observables, key)
    return get!(table.rows, key) do
        push!(table.keys, key)
        push!(table.degeneracies, 0)
        map((sums, o) -> push!(sums, o.zero()), table.sums, observables)
        length(table.keys)
    end
end

"""
    _enumerate_block(indexer, geometry, observables, block, block_size)

Visit the configurations of one block of `block_size` consecutive Gray codes
(blocks count from 0) and return their [`LevelTable`](@ref).

Consecutive Gray codes differ in a single spin, so the level key and the
magnetization are updated per flip. The energy is recomputed from the integer
key for every configuration, so no roundoff accumulates along the block.
"""
function _enumerate_block(indexer::LevelIndexer, geometry, observables, block, block_size)
    start = block * block_size
    code = start ⊻ (start >> 1)
    spins = Int8[isodd(code >> (site - 1)) ? 1 : -1 for site in 1:geometry.n_sites]
    key = _level_key(indexer, geometry, spins)
    state = IsingState(spins, _level_energy(indexer, key), sum(Int, spins))
    table = LevelTable(indexer, observables)

    for index in start:(start + block_size - 1)
        if index > start
            site = trailing_zeros(index) + 1
            key = _flipped_level_key(key, indexer, geometry, spins, site)
            state.energy = _level_energy(indexer, key)
            state.magnetization -= 2 * spins[site]
            spins[site] = -spins[site]
        end
        row = _level_row!(table, observables, key)
        table.degeneracies[row] += 1
        map(table.sums, observables) do sums, o
            sums[row] = _accumulate(sums[row], o.value(state))
            nothing
        end
    end
    return table
end

function _merge_levels!(table::LevelTable, other::LevelTable, observables)
    for (other_row, key) in enumerate(other.keys)
        row = _level_row!(table, observables, key)
        table.degeneracies[row] += other.degeneracies[other_row]
        map(table.sums, other.sums) do sums, other_sums
            sums[row] = _accumulate(sums[row], other_sums[other_row])
            nothing
        end
    end
    return table
end

"""
    enumerate_states(model::IsingModel, geometry;
        measurements = Symbol[], max_sites = 30)

Visit all `2^n_sites` configurations of a small Ising system and return them
as an [`ExactEnsemble`](@ref), from which [`analyze(ensemble, T)`](@ref) gives
exact thermal averages at any temperature.

The observables are the ones a Monte Carlo run measures: the always-on set of
[`observables`](@ref) and [`derived_observables`](@ref) plus the optional
`measurements`, evaluated by the same functions. Any geometry, couplings of
either sign, and nonzero fields are supported.

The run time doubles with every added site and grows with the cost of the
requested `measurements`; correlations and structure factors are far more
expensive than scalars. Memory follows the number of energy levels, not the
number of configurations. The enumeration runs in parallel over Julia threads
(start Julia with `--threads auto`), split into blocks that do not depend on
the thread count, so the result is bit-for-bit identical for any number of
threads.

# Arguments

- `model`: The [`IsingModel`](@ref) to enumerate.
- `geometry`: The lattice geometry.
- `measurements`: Optional measurement names to include (see
  [`available_measurements`](@ref)).
- `max_sites`: Largest system accepted, a guard against starting an
  enumeration that will not finish. Raise it to enumerate larger systems, up
  to 62 sites.

# Throws

`ArgumentError` if `geometry` has more than `max_sites` (or 62) sites, if
`model` and `geometry` are incompatible (see
[`validate_model_geometry`](@ref)), if `measurements` are rejected by
[`MeasurementContainer`](@ref), or if `model` is not an [`IsingModel`](@ref).

# Returns

An [`ExactEnsemble`](@ref).
"""
function enumerate_states(
    model::IsingModel,
    geometry::Geometry;
    measurements = Symbol[],
    max_sites::Int = 30,
)
    validate_model_geometry(model, geometry)
    n_sites = geometry.n_sites
    n_sites <= max_sites || throw(ArgumentError(
        "enumerating $n_sites sites means visiting 2^$n_sites configurations; " *
        "the limit is max_sites = $max_sites (raise it to enumerate anyway)"))
    n_sites <= 62 || throw(ArgumentError(
        "enumeration supports at most 62 sites, got $n_sites"))

    # Never measured into: the container only resolves `measurements` into the
    # observables a Monte Carlo run would record.
    container = MeasurementContainer(model, geometry, 2, 2;
        measurements = measurements, time_series = :none)
    return _enumerate_states(
        LevelIndexer(model, geometry), geometry, container.observables, container.derived)
end

enumerate_states(model::AbstractModel, ::Geometry; kwargs...) = throw(ArgumentError(
    "exact enumeration is only implemented for IsingModel, got $(nameof(typeof(model)))"))

# Function barrier: the key length K of the indexer and the observable tuple
# are only known at run time in `enumerate_states`.
function _enumerate_states(indexer::LevelIndexer, geometry, observables, derived)
    # The block layout depends on the system size alone, and blocks are merged
    # in order, so floating-point sums do not depend on the thread count.
    n_sites = geometry.n_sites
    block_bits = max(n_sites - 7, min(n_sites, 10))
    n_blocks = 1 << (n_sites - block_bits)
    tables = Vector{typeof(LevelTable(indexer, observables))}(undef, n_blocks)
    Threads.@threads :dynamic for block in 1:n_blocks
        tables[block] = _enumerate_block(
            indexer, geometry, observables, block - 1, 1 << block_bits)
    end
    table = foldl((a, b) -> _merge_levels!(a, b, observables), tables)

    energies = [_level_energy(indexer, key) for key in table.keys]
    order = sortperm(energies)
    names = map(o -> o.name, observables)
    sums = NamedTuple{names}(map(s -> s[order], table.sums))
    return ExactEnsemble(energies[order], table.degeneracies[order], sums, derived, n_sites)
end

"""
    analyze(ensemble::ExactEnsemble, T)

Compute the exact thermal averages of an [`ExactEnsemble`](@ref) at
temperature `T`.

Primary averages are Boltzmann-weighted sums over the energy levels. Derived
quantities come from the same [`DerivedObservable`](@ref) definitions as in a
Monte Carlo analysis, evaluated on the exact averages, so both use the same
names and normalizations.

# Arguments

- `ensemble`: The enumerated system (see [`enumerate_states`](@ref)).
- `T`: Temperature; must be strictly positive.

# Throws

`ArgumentError` if `T` is not positive.

# Returns

A named tuple `(primary = ..., derived = ..., autocorrelation = ...)` of the
same shape as [`analyze`](@ref) returns for a [`MeasurementContainer`](@ref).
Every error is zero and `autocorrelation` is empty.
"""
function analyze(ensemble::ExactEnsemble, T)
    T > 0 || throw(ArgumentError("T must be > 0, got $T"))
    # Energies are ascending, so measuring them from the first level keeps the
    # largest weight at 1.
    weights = exp.(-(ensemble.energies .- first(ensemble.energies)) ./ T)
    Z = sum(weights .* ensemble.degeneracies)
    averages = map(sums -> sum(weights .* sums) ./ Z, ensemble.sums)
    return _exact_analysis(averages, ensemble.derived, T, ensemble.n_sites)
end

# Arrange exact averages (a collection of name => value pairs) like the result
# of a Monte Carlo analysis, evaluating the derived quantities on them.
function _exact_analysis(averages, derived_specs, T, n_sites)
    primary = Dict(name => (average, zero(average)) for (name, average) in pairs(averages))

    # Two identical jackknife samples reduce the bias-corrected jackknife
    # estimator to the function value at the exact averages, with zero error.
    jk = Dict(name => [average, average] for (name, average) in pairs(averages))
    derived = NamedTuple()
    for d in derived_specs
        derived = merge(derived, d.compute(jk, T, n_sites))
    end
    return (primary = primary, derived = derived,
            autocorrelation = Dict{Symbol, AutocorrelationResult}())
end

"""
    enumerate_Ts(model, geometry, Ts; measurements = Symbol[],
        max_sites = 30, root = "results", save = true)

Compute exact results at every temperature in `Ts` by enumerating all
configurations of a small Ising system: one [`enumerate_states`](@ref) call,
followed by [`analyze(ensemble, T)`](@ref) at each temperature. Unless
`save = false`, the combined results are saved with
[`save_enumeration_results`](@ref).

This is the exact counterpart of [`sweep_Ts`](@ref): the results have the same
shape, names, and normalizations, so a Monte Carlo sweep over the same `Ts`
and `measurements` can be compared entry by entry. There is no algorithm,
state, or random number generator, and every error is zero.

At zero field the exact signed `:magnetization` vanishes at every temperature,
while a local-update run below the ordering temperature can stay in one of the
two symmetry-related phases. Compare `:abs_magnetization` or
`:magnetization_squared` there, or average over many independent runs.

# Arguments

- `model`: The [`IsingModel`](@ref) to enumerate.
- `geometry`: The lattice geometry.
- `Ts`: Temperatures to evaluate, in any order.
- `measurements`: Optional measurement names to include.
- `max_sites`: Largest system accepted (see [`enumerate_states`](@ref)).
- `root`: Base directory passed to [`save_enumeration_results`](@ref).
- `save`: Save the results under `root` (default `true`). With `save = false`
  nothing is written; the returned results are the only output.

# Throws

`ArgumentError` if any temperature in `Ts` is not positive, or if
[`enumerate_states`](@ref) rejects the system or the `measurements`. All of
these are checked before the enumeration starts.

# Returns

A vector with one [`analyze`](@ref) result per temperature in `Ts`.
"""
function enumerate_Ts(
    model::AbstractModel,
    geometry::Geometry,
    Ts;
    measurements = Symbol[],
    max_sites::Int = 30,
    root::AbstractString = "results",
    save::Bool = true,
)
    # `Ts` is iterated several times; see `sweep_Ts`.
    Ts = collect(Ts)
    for T in Ts
        T > 0 || throw(ArgumentError("T must be > 0, got $T"))
    end

    ensemble = enumerate_states(model, geometry;
        measurements = measurements, max_sites = max_sites)
    results = [analyze(ensemble, T) for T in Ts]

    save && save_enumeration_results(results, Ts, model, geometry;
        root = root, measurements = measurements)
    return results
end
