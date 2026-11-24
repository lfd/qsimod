export TDVP, TDVP_subspace_expansion, TEBD

function TDVP(H, psi, measurementFunction::Function, tau, ttotal, cutoff; locality=1)
    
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


function TDVP_subspace_expansion(H, psi, measurementFunction::Function, tau, ttotal, cutoff)

    measurements = []
    for t in 0.0:tau:ttotal
        measurement = measurementFunction(psi)
        push!(measurements, measurement)

        t ≈ ttotal && break
    
        psi = expand(psi, H;
            alg = "global_krylov",
            krylovdim = 3,
            cutoff = 1e-10,
            apply_kwargs = (; maxdim = 100)
        )

        psi = tdvp(H, -im*tau, psi;
            nsite=1,
            normalize=true,
            cutoff = cutoff
        )

        truncate!(psi; maxdim = 100, cutoff = 1e-10)
    end

    return measurements
end

function TDVP_subspace_expansion(H, psi, observable, tau, ttotal, cutoff)
    measure = (psi) -> expect(psi, observable)
    return TDVP_subspace_expansion(H, psi, measure, tau, ttotal, cutoff)
end


function TEBD(ops, psi, tau, ttotal, measurementFunction::Function, cutoff)    
    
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

function TEBD(ops, psi, tau, ttotal, observable, cutoff)
    measure = (psi) -> expect(psi, observable)
    return TEBD(ops, psi, tau, ttotal, measure, cutoff)
end


struct MeasurementObserver <: AbstractObserver
    H::MPO
    dt::Float64
    measurementFunction::Function
    measurements::Vector{Vector{Float64}}
end
 
function ITensorMPS.measure!(o::MeasurementObserver; kwargs...)
    kw = Dict(kwargs)
    state = kw[:state]

    measurement = o.measurementFunction(state)
    push!(o.measurements, measurement)
    return nothing
end