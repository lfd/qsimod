module TimeEvoTN

using ITensors
using ITensorMPS
using PrecompileTools

include("python_interface.jl")
include("time_evolution.jl")
include("hamiltonians.jl")
include("sitetypes.jl")
include("utils.jl")

#=
The following code is only executed during precompilation once after very code change. 
=#
@setup_workload begin
    # setup code: runs during precompilation but is NOT cached
    system_args = Dict(
        "sitetypes" => Dict(
            "sitetype" => "S=1/2",
            "dim" => nothing 
        ),
        "N" => 6,
        "hamiltonian" => [[0.5, "S+", 1, "S-", 2], [0.5, "S+", 2, "S-", 1], [0.5, "Sz", 1, "Sz", 2], [0.5, "S+", 2, "S-", 3], [0.5, "S+", 3, "S-", 2], [0.5, "Sz", 2, "Sz", 3], [0.5, "S+", 3, "S-", 4], [0.5, "S+", 4, "S-", 3], [0.5, "Sz", 3, "Sz", 4], [0.5, "S+", 4, "S-", 5], [0.5, "S+", 5, "S-", 4], [0.5, "Sz", 4, "Sz", 5], [0.5, "S+", 5, "S-", 6], [0.5, "S+", 6, "S-", 5], [0.5, "Sz", 5, "Sz", 6]],
        "initial_state" => [0,1,0,1,0,1],

    )
    simulation_args = Dict(
        "observable" => [[1.0, "X", 1]],
        "locality" => 2,
        "time_step" => 0.05,
        "ttotal" => 2,
        "cutoff" => 1e-8
    )

    @compile_workload begin
        run_TDVP(system_args, simulation_args)
    end

    system_args["hamiltonian"] = [[[0.5, "X", 1, "Y", 2]], [[(0.25), "X", 1, "X", 2], [(0.25), "Y", 1, "Y", 2], [(0.125), "Z", 1, "Z", 2], [(0.25), "X", 3, "X", 4], [(0.25), "Y", 3, "Y", 4], [(0.125), "Z", 3, "Z", 4], [(0.25), "X", 5, "X", 6], [(0.25), "Y", 5, "Y", 6], [(0.125), "Z", 5, "Z", 6]]]
    @compile_workload begin
        run_TEBD(system_args, simulation_args)
    end
end

end # module TimeEvoTN
