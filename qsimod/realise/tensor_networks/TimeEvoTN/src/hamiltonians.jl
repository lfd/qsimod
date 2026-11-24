using ITensors, ITensorMPS

export tilted_bose_hubbard_chain, ising_magnet, heisenberg_chain, XXZ_magnet, quantum_ising_chain,
qubit_register, two_component_bose_hubbard_2Boson, two_component_bose_hubbard, rydberg_tweezer_array,
tilted_bose_hubbard_chain_2local_opsum
export longitudinal_site_field_string, longitudinal_site_field_charge, charge_density

function tilted_bose_hubbard_chain(N, sites, J, U, delta, Delta)
    assertHomoSiteType(sites, "Boson")

	opsum = OpSum()

    for i in 0:(2*N - 3)
        j = i+1
        opsum += -J, "adag", j, "a", j+1
        opsum += -J, "adag", j+1, "a", j
    end

    for i in 0:(2*N - 2)
        j = i+1
        opsum += U/2, "n", j, "n", j
        opsum -= U/2, "n", j
        
        eps = ((-1)^(i))*(delta/2) + (i)*Delta
        opsum += eps, "n", j
    end

    return MPO(opsum, sites)
end

function tilted_bose_hubbard_chain_2local_opsum(j, N, sites, U, J, delta, Delta)
	assertHomoSiteType(sites, "Boson")
    
    opsum = OpSum()
    
    if j < N
        opsum += -J, "adag", 1, "a", 2
        opsum += -J, "adag", 2, "a", 1
    end
    
    opsum += U/2, "n", 1, "n", 1
    opsum += (-U/2), "n", 1

    eps = ((-1)^(j-1))*(delta/2) + (j-1)*Delta
    opsum += eps, "n", 1

    j2 = j < N ? j+1 : j
    return MPO(opsum, sites[j:j2])
end

function tilted_bose_hubbard_chain_2local(j, N, sites, U, J, delta, Delta)
	assertHomoSiteType(sites, "Boson")
    
    j2 = j < N ? j+1 : j
    
    n = op("n", sites[j])
    id = op("I", sites[j2]) # needed for contracting itensors of same dimension

    nn_local = U/2 * product(n, n)
    nn_local = j < N ? nn_local * id : nn_local
    
    
    n_local = (-U/2) * n
    n_local = j < N ? n_local * id : n_local

    eps = ((-1)^(j-1))*(delta/2) + (j-1)*Delta
    n2_local = eps * n
    n2_local = j < N ? n2_local * id : n2_local

    hj = nn_local
    hj += n_local 
    hj += n2_local

    if j < N
        hj += -J * (op("adag", sites[j]) * op("a", sites[j2]))
        hj += -J * (op("a", sites[j]) * op("adag", sites[j2]))
    end

    return hj
end

function ising_magnet(N, sites, J_x, h_z, h_x)
    assertHomoSiteType(sites, "Qubit")
    opsum = OpSum()
    
    for j in 1:(N-1)
        opsum += J_x, "Sz", j, "Sz", j+1
    end

    for j in 1:N
        opsum -= h_z, "Sz", j
        opsum -= h_x, "Sx", j
    end

    return MPO(opsum, sites)
end

function heisenberg_chain(N, sites, J_x, J_y, J_z)
    assertHomoSiteType(sites, "S=1/2")

    opsum = OpSum()
    
    for j in 1:(N-1)
        opsum += J_z, "Sz", j, "Sz", j+1
        opsum += J_x, "S+", j, "S-", j+1
        opsum += J_y, "S-", j, "S+", j+1
    end

    return MPO(opsum, sites)
end

function XXZ_magnet(N, sites, J_xy, Delta)
    assertHomoSiteType(sites, "S=1/2")

    opsum = OpSum()
    
    for j in 1:(N-1)
        opsum += J_xy, "Sx", j, "Sx", j+1
        opsum += J_xy, "Sy", j, "Sy", j+1

        opsum += Delta, "Sz", j, "Sz", j+1
    end

    return MPO(opsum, sites)
end

function J_r(r, J)
    beta=0.78
    return J*exp(-beta*(r-1))
end
function longitudinal_site_field_string(i, N, J)
    LIMIT = 1000 # approximation limit; original formulation sums until infinity

    delta_h = 0
    delta_h -= J_r(i, J)

    for r in (i+1):(i+1+LIMIT)
        delta_h += J_r(r, J)
    end

    delta_h -= J_r(N+1-i, J)

    for r in (N+2-i):((N+2-i)+LIMIT)
        delta_h += J_r(r, J)
    end

    # for comparison with numerical values in paper
    #@show -(delta_h + 0.6*J)/J  delta_h
    return delta_h
end

function longitudinal_site_field_charge(i, N, J)
    delta_h = 0
    for r in i:(N-i)
        delta_h += J_r(r, J)
    end

    return delta_h
end

function quantum_ising_chain(N, sites, J, h, g, longitudinal_field::Function)
    #=
    Quantum ising chain model from:
    # De, A., Lerose, A., Luo, D. et al. String-breaking dynamics in a quantum simulator. Nat. Phys. (2026). https://doi.org/10.1038/s41567-026-03422-0
    =#
    assertHomoSiteType(sites, "S=1/2")

    opsum = OpSum()
    for i in 1:(N)
        for j in 1:(i-1)
            opsum += -J_r(abs(i-j), J), "Z", i, "Z", j    
        end
    end

    for j in 1:N
        # i starts at 1, bc J_1 = J
        delta_h = longitudinal_field(j, N, J)
        opsum += -(h + delta_h), "Z", j
    end

    for j in 1:N
        opsum += -g, "X", j
    end

    return MPO(opsum, sites)
end

function charge_density(psi)
    C = correlation_matrix(psi, "Z", "Z")   # "Z" = Pauli Z on S=1/2 sites, eigenvalues ±1
    return [(1 - real(C[i, i+1])) / 2 for i in 1:length(psi)-1]
end

function qubit_register(N, sites, m, k)
    assertHomoSiteType(sites, "Qubit")
    
    opsum = OpSum()
    for j in 0:(N-2)
        a, b, c = 2*j+1, 2*j+2, 2*j+3
        opsum += k/2, "S+", a, "S-", b, "S+", c
        opsum += k/2, "S-", c, "S+", b, "S-", a
    end

    for j in 0:(N-1)
        opsum += 0.5*m, "I", 2*j + 1 
        opsum += 0.5*m, "Sz", 2*j + 1 
    end

    return MPO(opsum, sites)
end

function two_component_bose_hubbard_2Boson(N, sites, t, U_uu, U_dd, U_ud)
    assertHomoSiteType(sites, "2-Boson")
    
    opsum = OpSum()
    for j in 1:(N-1)
        opsum += -t, "adagup", j, "aup", j+1
        opsum += -t, "aup", j, "adagup", j+1
        opsum += -t, "adagdown", j, "adown", j+1
        opsum += -t, "adown", j, "adagdown", j+1
    
        opsum += U_uu/2, "nup", j, "nup", j
        opsum -= U_uu/2, "nup", j

        opsum += U_dd/2, "ndown", j, "ndown", j
        opsum -= U_dd/2, "ndown", j

        opsum += U_ud, "nup", j, "ndown", j
    end

    return MPO(opsum, sites)
end

TWO_COMPONENT_BH_FLAVOUR = ("up", "down")
function get2BHIndex(j, flavour)
    return flavour==TWO_COMPONENT_BH_FLAVOUR[1] ? 2*j+1 : 2*j+2
end

function two_component_bose_hubbard(N, sites, t, U_uu, U_dd, U_ud)
    assertHomoSiteType(sites, "Boson")
    
    opsum = OpSum()
    for flavour in TWO_COMPONENT_BH_FLAVOUR
        for j in 0:(N-2)
            opsum += -t, "adag", get2BHIndex(j, flavour), "a", get2BHIndex(j+1, flavour)
            opsum += -t, "a", get2BHIndex(j, flavour), "adag", get2BHIndex(j+1, flavour)
        end
    end

    up = TWO_COMPONENT_BH_FLAVOUR[1]
    down = TWO_COMPONENT_BH_FLAVOUR[2]

    for j in 0:(N-1)
        opsum += U_uu/2, "n", get2BHIndex(j,up), "n", get2BHIndex(j,up)
        opsum += -U_uu/2, "n", get2BHIndex(j,up)

        opsum += U_dd/2, "n", get2BHIndex(j,down), "n", get2BHIndex(j,down)
        opsum += -U_dd/2, "n", get2BHIndex(j,down)

        opsum += U_ud, "n", get2BHIndex(j,up), "n", get2BHIndex(j,down)
    end

    return MPO(opsum, sites)
end

function rydberg_tweezer_array(Omega, J_m, theta_ij, M, N, sites)
    # Hamiltonian from https://arxiv.org/pdf/2312.14846
    J_mij = J_m#(m, i, j, r) -> (J_m[m]*(1 - 3*cos(theta_ij[i,j])^2))/r^3
    
    opsum = OpSum()
    for i in 1:N
        for j in 1:N 
            i == j && continue

            for m in 1:(M-1)
                opsum += J_mij(m, i, j, abs(i-j)),  "T$(m+1)_$(m)", i,  "T$(m)_$(m+1)", j
            end
        end
    end

    for i in 1:N
        for m in 1:(M-1)
            opsum += Omega[m], "T$(m)_$(m+1)", i,  "T$(m+1)_$(m)", i
        end
    end

    return MPO(opsum, sites)

end