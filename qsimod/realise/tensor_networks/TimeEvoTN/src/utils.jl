
export hertzToRadMs, radMsToHertz, constructLocalOps, plot_data, mpo_to_matrix, mps_to_vector

function hertzToRadMs(frequency_hz)
    # Convert an ordinary frequency in Hz to an energy in rad/ms
    return 2.0 * pi * frequency_hz * 1e-3
end

function radMsToHertz(energy)
    # Convert an energy in rad/ms to an ordinary frequency in Hz
    return energy * 1e3 / (2.0 * pi)
end

function constructLocalOps(N, tau, construct2localop)
    localOps = ITensor[]
    for j in 1:(N)
        
        H_local  = construct2localop(j)

        if H_local isa MPO
            H_local = contract(H_local)
        end
        
        U_local = exp(-im * tau / 2 * H_local)
        push!(localOps, U_local)
    end
    append!(localOps, reverse(localOps))

  return localOps
end

function mpo_to_matrix(H::MPO, sites)
    # Contract all MPO tensors into one big ITensor with indices (sites, sites')
    Hfull = H[1]
    for n in 2:length(H)
        Hfull *= H[n]
    end

    # Combine the site indices into single row/column indices.
    # reverse() makes site 1 the most significant, matching kron(A_1, A_2, ...)
    cR = combiner(reverse(prime.(sites))...)   # output (row) index
    cC = combiner(reverse(sites)...)           # input (column) index

    #=
    Combiner is a special tensor with the propety, that when contracted with an ITensor, it merges the indices of the ITensor into a single index. 
    combindind returns the merged index, which is necessary to give the matrx reppresentation the correct shape (column, row indices).
    =#
    Hc = Hfull * cR * cC
    return Matrix(Hc, combinedind(cR), combinedind(cC))

end

function mps_to_vector(psi::MPS)
    s = siteinds(psi)
    T = reduce(*, psi)                 # contract all tensors into one ITensor
    A = array(T, reverse(s)...)        # dense array with indices ordered (sN, ..., s1)
    return vec(A)                      # site 1 = slowest index, matches kron(v1, ..., vN)
end