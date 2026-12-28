import SpecialFunctions: besselix

"""
    ChainSpectrum

Eigenvalues of the nearest-neighbor transfer matrix `exp(K u·v)` of a spin
chain at reduced coupling `K = J / T`, with what [`transfer_matrix`](@ref)
needs to turn them into thermal averages (see [`chain_spectrum`](@ref)).

All values are divided by the largest eigenvalue, so they stay finite at low
temperature. The largest eigenvalue belongs to the uniform mode for either
sign of `K`.

# Fields

- `eigenvalues::Vector{Float64}`: Normalized eigenvalues; some are negative
  for an antiferromagnetic coupling.
- `first_derivatives::Vector{Float64}`: Derivatives of the eigenvalues with
  respect to `K`, with the same normalization.
- `second_derivatives::Vector{Float64}`: Second derivatives, likewise.
- `degeneracies::Vector{Float64}`: Multiplicity of each eigenvalue.
- `links::Vector{Tuple{Int,Int,Float64}}`: Pairs of modes connected by the
  spin operator, as `(a, b, weight)`. The correlation at distance `r` is the
  sum of `weight * λ_a^(N - r) * λ_b^r` over the links, divided by `Z`.
"""
struct ChainSpectrum
    eigenvalues::Vector{Float64}
    first_derivatives::Vector{Float64}
    second_derivatives::Vector{Float64}
    degeneracies::Vector{Float64}
    links::Vector{Tuple{Int,Int,Float64}}
end

"""
    chain_spectrum(model, K, N)

Return the [`ChainSpectrum`](@ref) of `model` at reduced coupling `K = J / T`.

- [`IsingModel`](@ref) and [`ClockModel`](@ref): the `q` eigenvalues
  `Σ_r exp(K cos(2πr/q)) cos(2πkr/q)` of the circulant `q × q` matrix, with
  `q = 2` for Ising spins (`2cosh(K)` and `2sinh(K)`).
- [`XYModel`](@ref): `2π I_n(K)` for every integer `n`, with `I_n` the
  modified Bessel function.
- [`HeisenbergModel`](@ref): `4π i_l(K)` with degeneracy `2l + 1`, with `i_l`
  the modified spherical Bessel function.

The two infinite spectra are truncated once the remaining modes no longer
contribute to a chain of `N` sites at machine precision (see
[`bessel_ratios`](@ref)).
"""
chain_spectrum(::IsingModel, K, N) = _discrete_chain_spectrum(2, K)
chain_spectrum(model::ClockModel, K, N) = _discrete_chain_spectrum(model.q, K)

function _discrete_chain_spectrum(q::Int, K)
    cosines = [cospi(2r / q) for r in 0:(q - 1)]
    exponents = K .* cosines
    weights = exp.(exponents .- maximum(exponents))
    transform(values) = [
        sum(values[r + 1] * cospi(2 * mod(k * r, q) / q) for r in 0:(q - 1))
        for k in 0:(q - 1)]
    norm = sum(weights)
    return ChainSpectrum(
        transform(weights) ./ norm,
        transform(weights .* cosines) ./ norm,
        transform(weights .* cosines .^ 2) ./ norm,
        ones(q),
        [(k, mod1(k + 1, q), 1.0) for k in 1:q],
    )
end

function chain_spectrum(::XYModel, K, N)
    ratios = bessel_ratios(0, K, N)
    # I_{-n} = I_n and I_n' = (I_{n-1} + I_{n+1}) / 2
    λ(n) = ratios[abs(n) + 1]
    λ1(n) = (λ(n - 1) + λ(n + 1)) / 2
    λ2(n) = (λ1(n - 1) + λ1(n + 1)) / 2
    n_max = length(ratios) - 3
    modes = (-n_max):n_max
    links = [(a, a + 1, 1.0) for a in 1:(length(modes) - 1)]
    return ChainSpectrum(λ.(modes), λ1.(modes), λ2.(modes), ones(length(modes)), links)
end

function chain_spectrum(::HeisenbergModel, K, N)
    ratios = bessel_ratios(0.5, K, N)
    # i_l' = (l i_{l-1} + (l + 1) i_{l+1}) / (2l + 1)
    λ(l) = l < 0 ? 0.0 : ratios[l + 1]
    λ1(l) = l < 0 ? 0.0 : (l * λ(l - 1) + (l + 1) * λ(l + 1)) / (2l + 1)
    λ2(l) = (l * λ1(l - 1) + (l + 1) * λ1(l + 1)) / (2l + 1)
    l_max = length(ratios) - 3
    modes = 0:l_max
    links = Tuple{Int,Int,Float64}[]
    for l in 0:(l_max - 1)
        push!(links, (l + 1, l + 2, l + 1.0), (l + 2, l + 1, l + 1.0))
    end
    return ChainSpectrum(λ.(modes), λ1.(modes), λ2.(modes), 2.0 .* modes .+ 1, links)
end

"""
    bessel_ratios(offset, K, N)

Return `I_{n + offset}(|K|) / I_offset(|K|)` for `n = 0, 1, …`, multiplied by
`(-1)^n` for negative `K`: the normalized eigenvalues of the XY (`offset = 0`)
and Heisenberg (`offset = 1/2`) chains.

The list ends three entries after the `N`-th power of a ratio, times the
largest degeneracy `2n + 1`, drops below `1e-20`. The extra entries keep the
derivatives of the last contributing mode exact.

# Throws

`ArgumentError` if `|K|` exceeds `1e5`, where roundoff in the averages is no
longer negligible.
"""
function bessel_ratios(offset, K, N)
    x = abs(Float64(K))
    x <= 1e5 || throw(ArgumentError(
        "|J / T| = $x is too large for the XY and Heisenberg transfer matrices; the limit is 1e5"))
    iszero(x) && return [1.0, 0.0, 0.0, 0.0]
    norm = besselix(offset, x)
    ratios = [1.0]
    n_small = 0
    while n_small < 3
        n = length(ratios)
        ratio = besselix(n + offset, x) / norm
        (2n + 1) * ratio^N < 1e-20 && (n_small += 1)
        push!(ratios, K < 0 && isodd(n) ? -ratio : ratio)
    end
    return ratios
end

"""
    validate_chain(model, geometry)

Check that `model` on `geometry` is a system [`transfer_matrix`](@ref) can
solve: a periodic one-dimensional lattice of at least two unit cells with one
site each, a single nearest-neighbor bond template, and zero field.

# Throws

`ArgumentError` if any of these conditions fails, if the model type is not
supported, or if `model` and `geometry` are incompatible (see
[`validate_model_geometry`](@ref)).

# Returns

`nothing`.
"""
function validate_chain(
    model::Union{IsingModel, XYModel, ClockModel, HeisenbergModel}, geometry::Geometry
)
    validate_model_geometry(model, geometry)
    (; L, periodic) = geometry.lattice
    length(L) == 1 && only(periodic) || throw(ArgumentError(
        "the transfer matrix requires a periodic one-dimensional lattice, got " *
        "L = $L, periodic = $periodic"))
    n_orbitals(geometry) == 1 || throw(ArgumentError(
        "the transfer matrix requires one site per unit cell, got $(n_orbitals(geometry))"))
    only(L) >= 2 || throw(ArgumentError(
        "the transfer matrix requires at least 2 sites, got $(only(L))"))
    displacements = [only(bond.displacement) for bond in geometry.bonds]
    length(displacements) == 1 && abs(only(displacements)) == 1 || throw(ArgumentError(
        "the transfer matrix requires a single nearest-neighbor bond, got bonds with " *
        "displacements $displacements"))
    all(iszero, fields(model)) || throw(ArgumentError(
        "the transfer matrix requires zero field, got h = $(fields(model))"))
    return nothing
end

validate_chain(model::AbstractModel, ::Geometry) = throw(ArgumentError(
    "the transfer matrix is not implemented for $(nameof(typeof(model)))"))

# Optional measurements the chain spectrum determines.
const _CHAIN_MEASUREMENTS =
    (:raw_correlation, :connected_correlation, :magnetization_per_orbital, :structure_factor)

# Observable and derived-quantity specifications of a chain run, resolved once
# per run. The container is never measured into; see `enumerate_states`.
function _chain_container(model, geometry, measurements)
    validate_chain(model, geometry)
    unavailable = setdiff(Symbol.(collect(measurements)), _CHAIN_MEASUREMENTS)
    isempty(unavailable) || throw(ArgumentError(
        "measurements $unavailable are not available from the transfer matrix; " *
        "available: $(collect(_CHAIN_MEASUREMENTS))"))
    return MeasurementContainer(model, geometry, 2, 2;
        measurements = measurements, time_series = :none)
end

"""
    _chain_averages(model, geometry, T, names)

Compute the exact averages of the observables in `names`, as a `Dict` from
observable name to value. Names the transfer matrix does not determine are
left out.

With normalized eigenvalues `λ`, degeneracies `d`, and `Z = Σ d λ^N`, the
energy moments follow from the first two derivatives of `ln Z` with respect to
`K = J / T`, and the correlation function from the operator insertions in
[`ChainSpectrum`](@ref). The magnetization moments and the structure factor
are sums over the correlation function. At zero field the averages of the
magnetization components vanish, and their squares share `⟨m²⟩` equally.
"""
function _chain_averages(model, geometry, T, names)
    N = geometry.n_sites
    J = Float64(only(couplings(model)))
    spectrum = chain_spectrum(model, J / T, N)
    λ, λ1, λ2 = spectrum.eigenvalues, spectrum.first_derivatives, spectrum.second_derivatives
    d = spectrum.degeneracies

    # On an odd antiferromagnetic ring the terms alternate in sign, and at low
    # temperature they cancel to below roundoff.
    Z = sum(d .* λ .^ N)
    Z > 1e-6 * sum(d .* abs.(λ) .^ N) || throw(ArgumentError(
        "T = $T is too low for the transfer matrix of an antiferromagnetic ring with an " *
        "odd number of sites (N = $N, J = $J): the partition function is lost to roundoff"))

    # First and second derivative of ln Z, each divided by N. The second is
    # centered on the first, which avoids subtracting terms of order N^2.
    slope = sum(d .* λ .^ (N - 1) .* λ1) / Z
    curvature = (N - 1) * sum(d .* λ .^ (N - 2) .* (λ1 .- slope .* λ) .^ 2) / Z +
        sum(d .* λ .^ (N - 1) .* λ2) / Z - slope^2
    energy = -J * slope

    correlation = [
        sum(weight * λ[a]^(N - r) * λ[b]^r for (a, b, weight) in spectrum.links) / Z
        for r in 0:(N - 1)]
    m_squared = sum(correlation) / N

    averages = Dict{Symbol,Any}(
        :energy => energy,
        :energy_squared => energy^2 + J^2 * curvature / N,
        :magnetization_squared => m_squared,
        :correlation => correlation,
        :magnetization_per_orbital => zeros(n_operator_components(model), 1),
    )
    if :structure_factor in names
        # c(r) = c(N - r), so the transform is real.
        phases = only(build_momentum_grid(geometry).phases)
        averages[:structure_factor] = complex.(real.(phases * correlation))
    end
    if model isa IsingModel
        averages[:magnetization] = 0.0
    else
        axes = (:x, :y, :z)[1:n_operator_components(model)]
        # Two-state clock spins point along ±x.
        two_state = model isa ClockModel && model.q == 2
        for axis in axes
            share = two_state ? Float64(axis === :x) : 1 / length(axes)
            averages[Symbol(:magnetization_, axis)] = 0.0
            averages[Symbol(:magnetization_, axis, :_squared)] = share * m_squared
        end
    end
    return filter(pair -> first(pair) in names, averages)
end

function _transfer_matrix(model, geometry, T, container)
    names = map(o -> o.name, container.observables)
    averages = _chain_averages(model, geometry, T, names)
    return _exact_analysis(averages, container.derived, T, geometry.n_sites)
end

"""
    transfer_matrix(model, geometry, T; measurements = Symbol[])

Compute exact thermal averages of a periodic spin chain at temperature `T`
from the eigenvalues of its transfer matrix.

[`IsingModel`](@ref), [`XYModel`](@ref), [`ClockModel`](@ref), and
[`HeisenbergModel`](@ref) are supported on a periodic one-dimensional lattice
with one site per unit cell, a single nearest-neighbor bond template, and zero
field. The coupling can have either sign. Unlike [`enumerate_states`](@ref)
this covers continuous spins, and the cost does not grow exponentially with
the number of sites.

The result holds the energy and magnetization moments, the specific heat, and
the susceptibilities under the same names and normalizations as a Monte Carlo
analysis. For the vector models it omits the mean magnitude `:magnetization`,
which the transfer matrix does not determine.

Roundoff limits the specific heat to an absolute accuracy of about
`1e-15 * N * (J / T)^2`.

# Arguments

- `model`: The model to solve.
- `geometry`: The lattice geometry (see [`validate_chain`](@ref)).
- `T`: Temperature; must be strictly positive.
- `measurements`: Optional measurement names to include, among
  `:raw_correlation`, `:connected_correlation`, `:magnetization_per_orbital`,
  and `:structure_factor`.

# Throws

`ArgumentError` if `T` is not positive, if [`validate_chain`](@ref) rejects
the system, if `measurements` contains any other name, or if `T` is too low
to resolve: `|J| / T` above `1e5` for XY and Heisenberg chains, or an
antiferromagnetic ring with an odd number of sites whose partition function is
lost to roundoff.

# Returns

A named tuple `(primary = ..., derived = ..., autocorrelation = ...)` of the
same shape as [`analyze`](@ref) returns for a [`MeasurementContainer`](@ref).
Every error is zero and `autocorrelation` is empty.
"""
function transfer_matrix(
    model::AbstractModel, geometry::Geometry, T::Real; measurements = Symbol[]
)
    T > 0 || throw(ArgumentError("T must be > 0, got $T"))
    container = _chain_container(model, geometry, measurements)
    return _transfer_matrix(model, geometry, T, container)
end

"""
    transfer_matrix_Ts(model, geometry, Ts; measurements = Symbol[],
        root = "results", save = true)

Compute exact results for a periodic spin chain at every temperature in `Ts`
with [`transfer_matrix`](@ref). Unless `save = false`, the combined results
are saved with [`save_transfer_matrix_results`](@ref).

Like [`enumerate_Ts`](@ref), this is an exact counterpart of
[`sweep_Ts`](@ref): the results have the same shape, names, and
normalizations, so a Monte Carlo sweep over the same `Ts` can be compared
entry by entry. Every error is zero.

# Arguments

- `model`: The model to solve.
- `geometry`: The lattice geometry (see [`validate_chain`](@ref)).
- `Ts`: Temperatures to evaluate, in any order.
- `measurements`: Optional measurement names to include (see
  [`transfer_matrix`](@ref)).
- `root`: Base directory passed to [`save_transfer_matrix_results`](@ref).
- `save`: Save the results under `root` (default `true`). With `save = false`
  nothing is written; the returned results are the only output.

# Throws

`ArgumentError` under the conditions listed for [`transfer_matrix`](@ref).

# Returns

A vector with one [`transfer_matrix`](@ref) result per temperature in `Ts`.
"""
function transfer_matrix_Ts(
    model::AbstractModel,
    geometry::Geometry,
    Ts;
    measurements = Symbol[],
    root::AbstractString = "results",
    save::Bool = true,
)
    # `Ts` is iterated several times; see `sweep_Ts`.
    Ts = collect(Ts)
    for T in Ts
        T > 0 || throw(ArgumentError("T must be > 0, got $T"))
    end

    container = _chain_container(model, geometry, measurements)
    results = [_transfer_matrix(model, geometry, T, container) for T in Ts]

    save && save_transfer_matrix_results(results, Ts, model, geometry;
        root = root, measurements = measurements)
    return results
end
