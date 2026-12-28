# Reference implementation: every observable summed over all configurations at
# one temperature, with energies recomputed from scratch.
function brute_force_averages(model, geometry, measurements, T)
    container = ucmc.MeasurementContainer(model, geometry, 2, 2;
        measurements = measurements, time_series = :none)
    N = geometry.n_sites
    Z = 0.0
    totals = Dict{Symbol,Any}(o.name => o.zero() for o in container.observables)
    for c in 0:(2^N - 1)
        spins = Int8.(2 .* digits(c; base = 2, pad = N) .- 1)
        state = ucmc.IsingState(spins, spin_energy(model, geometry, spins), sum(Int, spins))
        w = exp(-state.energy / T)
        Z += w
        for o in container.observables
            totals[o.name] = totals[o.name] .+ w .* o.value(state)
        end
    end
    return Dict(name => total ./ Z for (name, total) in totals)
end

function open_geometry(L)
    unit_cell = lu.UnitCell(
        lattice_vecs = [[1.0, 0.0], [0.0, 1.0]],
        basis_vecs = [[0.0, 0.0]],
    )
    lattice = lu.Lattice(L = L, periodic = [false, true])
    bonds = [lu.Bond(orbitals = (1, 1), displacement = [1, 0]),
             lu.Bond(orbitals = (1, 1), displacement = [0, 1])]
    return ucmc.Geometry(unit_cell, lattice, bonds)
end

@testset "enumerate_states matches a brute-force sum" begin
    all_measurements = ucmc.available_measurements(ucmc.IsingModel)
    open_measurements = setdiff(all_measurements, [:connected_correlation])
    cases = [
        (ucmc.IsingModel([1.0, 1.0], [0.0]), square_geometry(3), all_measurements),
        # inequivalent couplings of either sign, irrational ratio, and a field
        (ucmc.IsingModel([1.0, -sqrt(2)], [0.3]), square_geometry(3), all_measurements),
        (ucmc.IsingModel([1.0, 0.7], [0.5, -0.25]), two_orbital_geometry(2), all_measurements),
        (ucmc.IsingModel([1.0, 1.0, 1.0], [0.0]), triangular_geometry(3), all_measurements),
        # integer parameters, one of them zero
        (ucmc.IsingModel([1, 0], [2]), square_geometry(3), all_measurements),
        # open boundary; more sites than one enumeration block holds
        (ucmc.IsingModel([1.0, 0.5], [0.1]), open_geometry([3, 4]), open_measurements),
        # wrapping around a dimension of size 1 bonds sites to themselves
        (ucmc.IsingModel([1.0, 0.5], [0.1]), open_geometry([3, 1]), open_measurements),
        # no couplings or fields: a single level
        (ucmc.IsingModel([0.0, 0.0], [0.0]), square_geometry(2), all_measurements),
    ]
    for (model, geometry, measurements) in cases
        ensemble = ucmc.enumerate_states(model, geometry; measurements = measurements)
        @test ensemble isa ucmc.ExactEnsemble
        @test sum(ensemble.degeneracies) == 2^geometry.n_sites
        @test issorted(ensemble.energies)
        for T in (0.8, 3.0)
            exact = brute_force_averages(model, geometry, measurements, T)
            result = ucmc.analyze(ensemble, T)
            @test keys(result.primary) == keys(exact)
            for (name, average) in exact
                value, err = result.primary[name]
                @test isapprox(value, average; rtol = 1e-10, atol = 1e-12)
                @test all(iszero, err)
            end
        end
    end
end

@testset "ExactEnsemble levels" begin
    # 2x2 periodic Ising: each bond appears twice, so E = -8, 0, 8
    model = ucmc.IsingModel([1.0, 1.0], [0.0])
    ensemble = ucmc.enumerate_states(model, square_geometry(2))
    @test ensemble.energies == [-8.0, 0.0, 8.0]
    @test ensemble.degeneracies == [2, 12, 2]
    @test occursin("16 configurations in 3 energy levels", sprint(show, ensemble))
end

@testset "analyze derived quantities of an ExactEnsemble" begin
    geometry = two_orbital_geometry(2)
    N = geometry.n_sites
    model = ucmc.IsingModel([1.0, 0.7], [0.5, -0.25])
    ensemble = ucmc.enumerate_states(model, geometry;
        measurements = [:connected_correlation, :binder_cumulant])
    T = 1.3
    (; primary, derived, autocorrelation) = ucmc.analyze(ensemble, T)
    average(name) = first(primary[name])

    @test derived.specific_heat ≈ N * (average(:energy_squared) - average(:energy)^2) / T^2
    @test derived.susceptibility ≈
        N * (average(:magnetization_squared) - average(:magnetization)^2) / T
    @test derived.binder_cumulant ≈
        1 - average(:magnetization_fourth) / (3 * average(:magnetization_squared)^2)
    m = average(:magnetization_per_orbital)
    @test derived.correlation_connected ≈ [
        average(:correlation)[r] - m[1, c.orbitals[1]] * m[1, c.orbitals[2]]
        for (r, c) in enumerate(derived.correlation_classes)]
    @test derived.specific_heat_err == derived.susceptibility_err == 0
    @test all(iszero, derived.correlation_connected_err)
    @test isempty(autocorrelation)

    # fluctuation formula against a numerical derivative of the energy
    dT = 1e-4
    e_plus, e_minus = (first(ucmc.analyze(ensemble, t).primary[:energy]) for t in (T + dT, T - dT))
    @test isapprox(derived.specific_heat, (e_plus - e_minus) / 2dT; rtol = 1e-6)

    # low temperature: the weights must not overflow
    cold = ucmc.analyze(ensemble, 1e-3)
    @test first(cold.primary[:energy]) ≈ first(ensemble.energies) / N
end

@testset "enumeration validation" begin
    geometry = square_geometry(2)
    model = ucmc.IsingModel([1.0, 1.0], [0.0])
    @test_throws ArgumentError ucmc.enumerate_states(model, geometry; max_sites = 3)
    @test_throws ArgumentError ucmc.enumerate_states(model, square_geometry(8); max_sites = 64)
    @test_throws ArgumentError ucmc.enumerate_states(ucmc.IsingModel([1.0], [0.0]), geometry)
    @test_throws ArgumentError ucmc.enumerate_states(model, geometry; measurements = [:bogus])
    @test_throws ArgumentError ucmc.enumerate_states(ucmc.XYModel([1.0, 1.0], [0.0]), geometry)
    @test_throws ArgumentError ucmc.analyze(ucmc.enumerate_states(model, geometry), 0.0)
    @test_throws ArgumentError ucmc.enumerate_Ts(model, geometry, [1.0, -1.0]; save = false)
    @test_throws ArgumentError ucmc.enumerate_Ts(
        ucmc.XYModel([1.0, 1.0], [0.0]), geometry, [1.0]; save = false)
end

@testset "enumerate_Ts end-to-end" begin
    geometry = square_geometry(2)
    model = ucmc.IsingModel([1.0, 1.0], [0.2])
    Ts = [3.0, 1.5]
    root = mktempdir()

    results = ucmc.enumerate_Ts(model, geometry, (T for T in Ts); root = root, save = false)
    @test isempty(readdir(root))
    ensemble = ucmc.enumerate_states(model, geometry)
    @test [r.primary for r in results] == [ucmc.analyze(ensemble, T).primary for T in Ts]
    @test [r.derived for r in results] == [ucmc.analyze(ensemble, T).derived for T in Ts]

    measurements = [:connected_correlation, :structure_factor]
    ucmc.enumerate_Ts(model, geometry, Ts; measurements = measurements, root = root)
    dir = ucmc.enumeration_dirname(model, geometry; root = root)
    @test readdir(root) == [basename(dir)]
    @test sort(readdir(dir)) == ["correlation_results.csv", "magnetization_per_orbital_results.csv",
        "measurement_results.csv", "metadata.txt", "structure_factor_results.csv"]
    @test startswith(readline(joinpath(dir, "measurement_results.csv")),
        "temperature,observable,value,error")
    metadata = readlines(joinpath(dir, "metadata.txt"))
    @test "method = exact enumeration" in metadata
    @test "n_configurations = 16" in metadata
    @test "measurements = $measurements" in metadata

    # a run without the optional measurements removes their files
    ucmc.enumerate_Ts(model, geometry, Ts; root = root)
    @test sort(readdir(dir)) == ["measurement_results.csv", "metadata.txt"]
    @test_throws ArgumentError ucmc.save_enumeration_results(results, [1.0], model, geometry; root = root)
end

@testset "sweep_Ts agrees with enumerate_Ts" begin
    geometry = square_geometry(3)
    model = ucmc.IsingModel([1.0, 1.0], [0.1])
    Ts = [3.5, 2.5]
    measurements = [:abs_magnetization]
    exact = ucmc.enumerate_Ts(model, geometry, Ts; measurements = measurements, save = false)
    for algorithm in (ucmc.MetropolisAlgorithm(), ucmc.SwendsenWangAlgorithm())
        sampled = ucmc.sweep_Ts(algorithm, model, geometry, ucmc.initialize_state(model, geometry),
            500, 20_000, 0, 20, Ts; simulated_annealing = false, measurements = measurements,
            save = false, rng = Xoshiro(2024))
        for (mc, ex) in zip(sampled, exact)
            for name in (:energy, :magnetization, :abs_magnetization)
                value, err = mc.primary[name]
                @test abs(value - first(ex.primary[name])) < 5 * err
            end
            @test abs(mc.derived.specific_heat - ex.derived.specific_heat) <
                5 * mc.derived.specific_heat_err
        end
    end
end
