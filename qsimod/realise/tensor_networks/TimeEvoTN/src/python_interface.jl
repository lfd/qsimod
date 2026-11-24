using PythonCall

export run_TDVP, run_TEBD, TDVP_subspace_expansion

"""Compute the time evolution of a quantum system using the time-dependent variational principle (TDVP) algorithm. 
    
    Arguments:
    - system_args: A dictionary containing the system parameters, including the Hamiltonian and initial state.
    - simulation_args: A dictionary containing the simulation parameters, including the time step, total time, and cutoff.
    - measure_time: A boolean indicating whether to measure the execution time of the simulation (default: false).
    
    Returns:
    - measurements: A vector of measurement results at each time step.

    Example for system_args:
    system_args = Dict(
        "sitetypes" => Dict(
            "sitetype" => "S=1/2",
            "dim" => nothing # maximal number of particles per site +1 (e.g bosons)
        ),
        "N" => 6,
        "hamiltonian" => [[0.5, "S+", 1, "S-", 2], [0.5, "S+", 2, "S-", 1], [0.5, "Sz", 1, "Sz", 2]], # hamiltonian as operator sum
        "initial_state" => [0,1,0,1,0,1] # single states can also be string like "up" or "down" for spin-1/2, or "L1", "L2", ... for Rydberg sites
    )
    
    Example for simulation_args:
    simulation_args = Dict(
        "observable" => [[1.0, "X", 1]],
        "locality" => 2, # number of sites to update at once in TDVP (1 or 2)
        "time_step" => 0.05,
        "ttotal" => 2,
        "cutoff" => 1e-8
    )
"""
function run_TDVP(system_args, simulation_args; measure_time=false)
    locality = simulation_args["locality"]
    tau = simulation_args["time_step"]
    ttotal = simulation_args["ttotal"]
    cutoff = simulation_args["cutoff"]

    sites, H, psi = create_system(system_args)
    measureFunction = create_observable(simulation_args["observable"], sites)
    time_evolution = () -> TDVP(H, psi, measureFunction, tau, ttotal, cutoff, locality=locality)

    if measure_time
        @time measurements = time_evolution()
    else
        measurements = time_evolution()
    end

    return measurements
end

"""Compute the time evolution of a quantum system using the time-dependent variational principle (TDVP) algorithm with subspace expansion. 

    The description of the arguments and return value is the same as for `run_TDVP`.
"""
function run_TDVP_with_subspace_expansion(system_args, simulation_args; measure_time=false)
    locality = simulation_args["locality"]
    tau = simulation_args["time_step"]
    ttotal = simulation_args["ttotal"]
    cutoff = simulation_args["cutoff"]

    sites, H, psi = create_system(system_args)
    measureFunction = create_observable(simulation_args["observable"], sites)
    time_evolution = () -> TDVP_subspace_expansion(H, psi, measureFunction, tau, ttotal, cutoff, locality=locality)
    
    if measure_time
        @time measurements = time_evolution()
    else
        measurements = time_evolution()
    end
    
    return measurements
end

"""Compute the time evolution of a quantum system using the time-evolving block decimation (TEBD) algorithm. 

    The description of the arguments and return value is the same as for `run_TDVP`.
    In this case is the `hamiltonian` argument in `system_args` a list of lists of operator sums, which are applied 
    in a trotteriesed way sequentially in TEBD. 
"""
function run_TEBD(system_args, simulation_args; measure_time=false)
    tau = simulation_args["time_step"]
    ttotal = simulation_args["ttotal"]
    cutoff = simulation_args["cutoff"]

    sites, trotterisedOps, psi = create_trotterised_system(system_args, tau)
    measureFunction = create_observable(simulation_args["observable"], sites)
    time_evolution = () -> TEBD(trotterisedOps, psi, tau, ttotal, measureFunction, cutoff)
    
    if measure_time
        @time measurements = time_evolution()
    else
        measurements = time_evolution()
    end

    return measurements
end

#=
Helper Functions
=#
function create_sites(system_args)
    sitetypes = system_args["sitetypes"]
    algebra = sitetypes["sitetype"]
    N = system_args["N"]
    dim = get!(sitetypes, "dim", nothing)
    conserve_qns = get!(system_args, "dim", false)

    if isnothing(dim)
        return siteinds(algebra, N; conserve_qns=conserve_qns)
    else
        return siteinds(algebra, N; conserve_qns=conserve_qns, dim=dim)
    end
end

function opsumlist_to_opsum(opsum_list)
    opsum = OpSum()
    for term in opsum_list
        t = pyconvert(Vector{Any}, term)      # PyList -> Julia Vector{Any}
        coeff = Float64(t[1])              # or Float64 if your coefficients are real
        rest = Tuple(
            x isa AbstractString ? String(x) : Int(x)   # op names -> String, sites -> Int
            for x in t[2:end]
        )
        opsum += (coeff, rest...)
    end

    return opsum
end

function opsumlist_to_itensor(opsum_list, sites)
    # Parse all terms first, so we know which sites are involved
    parsed = Tuple{Float64, Vector{Tuple{String,Int}}}[]
    involved = Set{Int}()

    for term in opsum_list
        t = pyconvert(Vector{Any}, term)
        coeff = Float64(t[1])
        ops = [(String(t[k]), Int(t[k+1])) for k in 2:2:length(t)-1]
        push!(parsed, (coeff, ops))
        union!(involved, (s for (_, s) in ops))
    end

    site_list = sort!(collect(involved))

    H = nothing
    for (coeff, ops) in parsed
        factors = ITensor[]
        for s in site_list
            # Operators on this site, in the order written in the term
            names = [name for (name, site) in ops if site == s]

            if isempty(names)
                # Pad with identity so all terms share the same indices
                push!(factors, op("Id", sites[s]))
            else
                A = op(names[1], sites[s])
                for name in names[2:end]
                    B = op(name, sites[s])
                    # Matrix product A*B on a single site (B acts first)
                    A = replaceprime(prime(A) * B, 2 => 1)
                end
                push!(factors, A)
            end
        end

        term_tensor = coeff * reduce(*, factors)
        H = isnothing(H) ? term_tensor : H + term_tensor
    end

    return H
end

function create_hamiltonian_from_opsum(system_args, sites)
    ham_opsum = system_args["hamiltonian"]    
    opsum = opsumlist_to_opsum(ham_opsum)
    return MPO(opsum, sites)
end

function create_initial_state(system_args, sites)
    state = system_args["initial_state"]
    state = map(string, state)
    return MPS(sites, state)
end

function create_system(system_args)
    sites = create_sites(system_args)
    H = create_hamiltonian_from_opsum(system_args, sites)
    psi = create_initial_state(system_args, sites)

    return sites, H, psi
end
function create_trotterised(system_args, sites, tau)
    opsums = system_args["hamiltonian"]

    localOps = ITensor[]
    for opsum_list in opsums
        H_local = opsumlist_to_itensor(opsum_list, sites)
        U_local = exp(-im * tau / 2 * H_local)
        push!(localOps, U_local)
    end
    append!(localOps, reverse(localOps))

  return localOps
end

function create_trotterised_system(system_args, tau)
    sites = create_sites(system_args)
    psi = create_initial_state(system_args, sites)
    trotterisedOps = create_trotterised(system_args, sites, tau)

    return sites, trotterisedOps, psi
end

function create_observable(observable_opsum, sites)

    if length(observable_opsum) > 1 || length(observable_opsum[1]) > 3
        opsum = opsumlist_to_opsum(observable_opsum)
        mpo = MPO(opsum, sites)

        measure = state -> innerProductReal(state, mpo)
            
        return measure
    else
        op_name = observable_opsum[1][2]
        op_site =observable_opsum[1][3]
        
        measure = state -> expect(state, op_name, sites=op_site:op_site)
    
        return measure
    end
end

function innerProductReal(psi, O)
    return real(inner(psi', O, psi))
end