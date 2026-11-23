using ITensors, ITensorMPS
include("utils.jl")

function TDVP(H, psi, measurementFunction::Function, tau, ttotal, cutoff, kwargs...; locality=1)
    
    measurements = []   
    # measure at t=0
    m0 = measurementFunction(psi)
    push!(measurements, m0)
    
    obs = MeasurementObserver(H, tau, measurementFunction, measurements)

    tdvp(H, -im*(ttotal), psi;
        time_step = -im*tau,
        (sweep_observer!) = obs,
        nsite = locality,
        cutoff = cutoff
    )

    return obs.measurements
end

function TDVP(H, psi, observable, tau, ttotal, cutoff, kwargs...; locality=1)
    measure = (psi) -> expect(psi, observable)
    return TDVP(H, psi, measure, tau, ttotal, cutoff, kwargs...; locality=locality)
end

function TEBD(ops, psi, tau, ttotal, measurementFunction::Function; cutoff=1e-8)    
    
    measurements = []
    
    for t in 0.0:tau:ttotal
        measurement = measurementFunction(psi)
        push!(measurements, measurement)
        
        t ≈ ttotal && break
        psi = apply(ops, psi; cutoff)
        normalize!(psi)
    end
    
    return measurements
end

function run_TDVP(system_args, simulation_args)

    sites, H, psi = create_system(system_args)
    measureFunction = create_observable(simulation_args["observable"], sites)

    locality = simulation_args["locality"]
    tau = simulation_args["time_step"]
    ttotal = simulation_args["ttotal"]
    cutoff = simulation_args["cutoff"]

    @time measurements = TDVP(H, psi, measureFunction, tau, ttotal, cutoff, locality=locality)
    return measurements
end

function run_TEBD(system_args, simulation_args)
    tau = simulation_args["time_step"]
    ttotal = simulation_args["ttotal"]
    cutoff = simulation_args["cutoff"]

    sites, trotterisedOps, psi = create_trotterised_system(system_args, tau)
    measureFunction = create_observable(simulation_args["observable"], sites)

    @time measurements = TEBD(trotterisedOps, psi, tau, ttotal, measureFunction; cutoff=cutoff)
    return measurements
end