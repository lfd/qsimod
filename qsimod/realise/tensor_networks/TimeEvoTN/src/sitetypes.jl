
function assertHomoSiteType(sites, expected_type)
    if !all(hastags(s, expected_type) for s in sites)
        throw("Requires homogeneous sites of type '$expected_type', but got: $(sites)")
    end
    nothing
end

#=
Sitetype for a 2-component bose-hubbard model, with 3 states per site: |up>, |0>, |down>
=#
function ITensors.space(::SiteType"2-Boson";
    conserve_qns = false,
    conserve_number = conserve_qns,
    dim = 3
    )
   
    
    if conserve_number
        return [
            QN("N", 1) => 1 # \ket up
            QN("N", 0) => 1 # \ket 0
            QN("N", 1) => 1 # \ket down
        ]
    end
    
    return dim
end
ITensors.state(::StateName"up", ::SiteType"2-Boson") = [1.0, 0, 0] 
ITensors.state(::StateName"0", ::SiteType"2-Boson") = [0, 1.0, 0]
ITensors.state(::StateName"down", ::SiteType"2-Boson") = [0, 0, 1.0]

ITensors.op(::OpName"adagup",::SiteType"2-Boson") =
    [0 1 0;
     0 0 0;
     0 0 0]

ITensors.op(::OpName"aup",::SiteType"2-Boson") =
    [0 0 0;
     1 0 0;
     0 0 0]

ITensors.op(::OpName"adagdown",::SiteType"2-Boson") =
    [0 0 0;
     0 0 0;
     0 1 0]


ITensors.op(::OpName"adown",::SiteType"2-Boson") =
    [0 0 0;
     0 0 1;
     0 0 0]

ITensors.op(::OpName"ndown", st::SiteType"2-Boson") = op(OpName"adagdown"(), st) * op(OpName"adown"(), st)
ITensors.op(::OpName"nup", st::SiteType"2-Boson") = op(OpName"adagup"(), st) * op(OpName"aup"(), st)

ITensors.op(::OpName"Spin", st::SiteType"2-Boson") = 1/2 * op(OpName"nup"(), st) - op(OpName"ndown"(), st)

ITensors.space(::SiteType"Rydberg"; levels::Int = 3) = levels

#=
Sitetype for a Rydberg atom with 3 levels: |L1>, |L2>, |L3>
=#
# Product states by level, e.g. "L1", "L2", ...
function ITensors.state(sn::StateName, ::SiteType"Rydberg", s::Index)
    m = match(r"^L(\d+)$", String(ITensors.name(sn)))
    isnothing(m) && error("Unknown state name $(ITensors.name(sn))")
    
    k = parse(Int, m.captures[1])
    1 <= k <= dim(s) || error("Level $k out of range for dim $(dim(s))")
    
    v = zeros(dim(s))
    v[k] = 1
    
    return v
end

# --- Operators: "T<a>_<b>" = |a><b| (use "T<a>_<a>" for projectors) --------
function ITensors.op(on::OpName, ::SiteType"Rydberg")
    d=3
    m = match(r"^T(\d+)_(\d+)$", String(ITensors.name(on)))
    isnothing(m) && error("Unknown operator name $(ITensors.name(on))")
    
    a, b = parse.(Int, m.captures)
    (1 <= a <= d && 1 <= b <= d) || error("Levels ($a,$b) out of range for dim $d")
    
    M = zeros(d, d)
    M[a, b] = 1.0
    
    return M
end

ITensors.op(on::OpName"Id", ::SiteType"Rydberg") = [
	1 0 0;
	0 1 0;
	0 0 1
]
