function chain_geometry(N; displacement = 1, periodic = true)
    unit_cell = lu.UnitCell(lattice_vecs = [[1.0]], basis_vecs = [[0.0]])
    lattice = lu.Lattice(L = [N], periodic = [periodic])
    return ucmc.Geometry(unit_cell, lattice,
        [lu.Bond(orbitals = (1, 1), displacement = [displacement])])
end

const chain_measurements = [:raw_correlation, :connected_correlation,
    :magnetization_per_orbital, :structure_factor]

# ⟨u_0 · u_1⟩ of two XY or Heisenberg spins joined by a coupling K, by direct
# integration over the angle between them.
function pair_correlation(measure, K)
    θs = range(0, π; length = 200_001)
    weights = [measure(θ) * exp(K * (cos(θ) - 1)) for θ in θs]
    weights[[1, end]] ./= 2
    return sum(weights .* cos.(θs)) / sum(weights)
end

scalar_value(result, name) = haskey(result.primary, name) ?
    first(result.primary[name]) : getproperty(result.derived, name)

@testset "transfer_matrix matches Ising enumeration" begin
    for (N, J) in ((2, 1.0), (3, 1.0), (6, 1.3), (7, 1.0), (6, -1.0), (7, -1.0), (5, 0.0))
        geometry = chain_geometry(N)
        model = ucmc.IsingModel([J], [0.0])
        Ts = [0.7, 1.5, 4.0]
        exact = ucmc.enumerate_Ts(model, geometry, Ts; measurements = chain_measurements, save = false)
        solved = ucmc.transfer_matrix_Ts(model, geometry, Ts; measurements = chain_measurements, save = false)
        for (a, b) in zip(solved, exact)
            @test keys(a.primary) == keys(b.primary)
            @test keys(a.derived) == keys(b.derived)
            for (name, (average, _)) in b.primary
                value, err = a.primary[name]
                @test isapprox(value, average; rtol = 1e-10, atol = 1e-11)
                @test all(iszero, err)
            end
            for name in (:specific_heat, :susceptibility, :correlation_connected)
                @test isapprox(getproperty(a.derived, name), getproperty(b.derived, name);
                    rtol = 1e-10, atol = 1e-11)
            end
            @test isempty(a.autocorrelation)
        end
    end
end

@testset "transfer_matrix matches clock enumeration" begin
    for (q, N, J) in ((2, 5, 1.0), (3, 5, 1.0), (3, 5, -1.0), (4, 4, 1.0), (5, 4, 0.8))
        geometry = chain_geometry(N)
        model = ucmc.ClockModel(q, [J], [0.0])
        container = ucmc.MeasurementContainer(model, geometry, 2, 2;
            measurements = chain_measurements, time_series = :none)
        T = 0.9
        Z = 0.0
        totals = Dict{Symbol,Any}(o.name => o.zero() for o in container.observables)
        for c in 0:(q^N - 1)
            spins = digits(c; base = q, pad = N)
            state = ucmc.ClockState(spins, clock_energy(model, geometry, spins),
                clock_mx(q, spins), clock_my(q, spins))
            w = exp(-state.energy / T)
            Z += w
            for o in container.observables
                totals[o.name] = totals[o.name] .+ w .* o.value(state)
            end
        end
        result = ucmc.transfer_matrix(model, geometry, T; measurements = chain_measurements)
        # the mean magnitude is the one observable the method cannot provide
        @test setdiff(keys(totals), keys(result.primary)) == Set([:magnetization])
        for (name, (value, _)) in result.primary
            @test isapprox(value, totals[name] ./ Z; rtol = 1e-10, atol = 1e-11)
        end
    end
end

@testset "transfer_matrix continuous spins" begin
    models = ((ucmc.XYModel, θ -> 1.0, 2), (ucmc.HeisenbergModel, sin, 3))
    for (M, measure, n_components) in models
        # two sites are joined by two bonds, one around each side of the ring
        for J in (1.0, -1.0), T in (0.7, 1.4)
            c = pair_correlation(measure, 2J / T)
            result = ucmc.transfer_matrix(M([J], [0.0]), chain_geometry(2), T;
                measurements = [:raw_correlation])
            @test first(result.primary[:energy]) ≈ -J * c rtol = 1e-7
            @test first(result.primary[:correlation]) ≈ [1, c] rtol = 1e-7
            @test first(result.primary[:magnetization_squared]) ≈ (1 + c) / 2 rtol = 1e-7
        end

        model = M([1.0], [0.0])
        # long chains approach the open-chain result c(r) = c(1)^r
        T = 0.8
        c = pair_correlation(measure, 1 / T)
        long = ucmc.transfer_matrix(model, chain_geometry(200), T; measurements = [:raw_correlation])
        @test first(long.primary[:energy]) ≈ -c rtol = 1e-7
        @test first(long.primary[:correlation])[1:6] ≈ c .^ (0:5) rtol = 1e-7

        # fluctuation formula against a numerical derivative of the energy
        for T in (0.05, 0.8, 1.5)
            geometry = chain_geometry(16)
            dT = 1e-4 * T
            e(t) = first(ucmc.transfer_matrix(model, geometry, t).primary[:energy])
            result = ucmc.transfer_matrix(model, geometry, T)
            @test result.derived.specific_heat ≈ (e(T + dT) - e(T - dT)) / 2dT rtol = 1e-6
            @test result.derived.susceptibility ≈
                16 * first(result.primary[:magnetization_squared]) / T
            @test result.derived.susceptibility_x ≈ result.derived.susceptibility / n_components
        end

        # equipartition at low temperature: n_components - 1 quadratic modes per
        # site, less the n_components - 1 that rotate the whole chain
        N = 16
        cold = ucmc.transfer_matrix(model, chain_geometry(N), 1e-4)
        @test cold.derived.specific_heat ≈ (n_components - 1) * (N - 1) / 2N rtol = 1e-3
        @test first(cold.primary[:energy]) ≈ -1 atol = 1e-3

        # independent spins
        free = ucmc.transfer_matrix(M([0.0], [0.0]), chain_geometry(4), 2.0;
            measurements = [:raw_correlation])
        @test first(free.primary[:correlation]) ≈ [1, 0, 0, 0]
        @test free.derived.susceptibility ≈ 1 / 2.0
        @test first(free.primary[:energy]) == 0
    end
end

@testset "clock chain limits" begin
    geometry = chain_geometry(16)
    names = (:energy, :energy_squared, :magnetization_squared, :specific_heat, :susceptibility)
    for T in (0.7, 2.2)
        # a 4-state clock spin is two independent Ising spins at half the coupling
        clock = ucmc.transfer_matrix(ucmc.ClockModel(4, [1.0], [0.0]), geometry, T)
        half = ucmc.transfer_matrix(ucmc.IsingModel([0.5], [0.0]), geometry, T)
        @test first(clock.primary[:energy]) ≈ 2 * first(half.primary[:energy])
        @test clock.derived.specific_heat ≈ 2 * half.derived.specific_heat
        # many clock states approach the XY model
        fine = ucmc.transfer_matrix(ucmc.ClockModel(64, [1.0], [0.0]), geometry, T)
        xy = ucmc.transfer_matrix(ucmc.XYModel([1.0], [0.0]), geometry, T)
        @test all(scalar_value(fine, name) ≈ scalar_value(xy, name) for name in names)
    end
end

@testset "transfer_matrix validation" begin
    geometry = chain_geometry(4)
    ising = ucmc.IsingModel([1.0], [0.0])
    solve(model, geometry, T = 1.0; kwargs...) = ucmc.transfer_matrix(model, geometry, T; kwargs...)

    @test_throws ArgumentError solve(ising, geometry, 0.0)
    @test_throws ArgumentError solve(ucmc.IsingModel([1.0], [0.1]), geometry)
    @test_throws ArgumentError solve(ucmc.IsingModel([1.0, 1.0], [0.0]), geometry)
    @test_throws ArgumentError solve(ising, chain_geometry(4; periodic = false))
    @test_throws ArgumentError solve(ising, chain_geometry(5; displacement = 2))
    @test_throws ArgumentError solve(ising, chain_geometry(1))
    @test_throws ArgumentError solve(ucmc.IsingModel([1.0, 1.0], [0.0]), square_geometry(3))
    @test_throws ArgumentError solve(PairingTestModel(), geometry)
    @test_throws ArgumentError solve(ising, geometry; measurements = [:binder_cumulant])
    @test_throws ArgumentError ucmc.transfer_matrix_Ts(ising, geometry, [1.0, -1.0]; save = false)

    # temperatures the method cannot resolve throw instead of returning noise
    @test_throws ArgumentError solve(ucmc.XYModel([1.0], [0.0]), geometry, 1e-6)
    @test_throws ArgumentError solve(ucmc.IsingModel([-1.0], [0.0]), chain_geometry(5), 0.05)
    @test first(solve(ising, geometry, 1e-6).primary[:energy]) ≈ -1

    # the bond direction does not matter
    @test solve(ising, chain_geometry(5; displacement = -1)).derived ==
        solve(ising, chain_geometry(5)).derived
end

@testset "transfer_matrix_Ts saves results" begin
    geometry = chain_geometry(6)
    model = ucmc.HeisenbergModel([1.0], [0.0])
    Ts = [2.0, 1.0]
    root = mktempdir()

    results = ucmc.transfer_matrix_Ts(model, geometry, (T for T in Ts); root = root, save = false)
    @test isempty(readdir(root))
    @test [r.primary for r in results] == [ucmc.transfer_matrix(model, geometry, T).primary for T in Ts]

    ucmc.transfer_matrix_Ts(model, geometry, Ts; measurements = chain_measurements, root = root)
    dir = ucmc.transfer_matrix_dirname(model, geometry; root = root)
    @test readdir(root) == [basename(dir)]
    @test sort(readdir(dir)) == ["correlation_results.csv", "magnetization_per_orbital_results.csv",
        "measurement_results.csv", "metadata.txt", "structure_factor_results.csv"]
    metadata = readlines(joinpath(dir, "metadata.txt"))
    @test "method = transfer matrix" in metadata
    @test "temperatures = $Ts" in metadata

    ucmc.transfer_matrix_Ts(model, geometry, Ts; root = root)
    @test sort(readdir(dir)) == ["measurement_results.csv", "metadata.txt"]
    @test_throws ArgumentError ucmc.save_transfer_matrix_results(results, [1.0], model, geometry; root = root)
end

@testset "sweep_Ts agrees with transfer_matrix_Ts" begin
    geometry = chain_geometry(8)
    Ts = [2.0, 1.0]
    cases = [
        (ucmc.XYModel([1.0], [0.0]), ucmc.WolffAlgorithm()),
        (ucmc.ClockModel(6, [1.0], [0.0]), ucmc.SwendsenWangAlgorithm()),
        (ucmc.HeisenbergModel([1.0], [0.0]), ucmc.HeatbathAlgorithm()),
    ]
    for (model, algorithm) in cases
        exact = ucmc.transfer_matrix_Ts(model, geometry, Ts; save = false)
        sampled = ucmc.sweep_Ts(algorithm, model, geometry, ucmc.initialize_state(model, geometry),
            500, 40_000, 2, 20, Ts; simulated_annealing = false, save = false, rng = Xoshiro(2024))
        for (mc, ex) in zip(sampled, exact)
            for name in (:energy, :energy_squared, :magnetization_squared, :magnetization_x_squared)
                value, err = mc.primary[name]
                @test abs(value - first(ex.primary[name])) < 5 * err
            end
            @test abs(mc.derived.specific_heat - ex.derived.specific_heat) <
                5 * mc.derived.specific_heat_err
        end
    end
end
