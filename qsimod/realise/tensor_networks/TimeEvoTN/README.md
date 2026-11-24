# Module Structure
| File | Contents |
|---|---|
|`TimeEvoTN.jl`|Main module file defining the public functions of the module and specifying the functions, which are precompiled when instantiated.|
|`time_evolution.jl`|Implementations of different tensor network time evolution algorithms including **TEBD** and **TDVP**.|
|`python_interface.jl`|Wrapper functions for computing the time evolution for a given setting (quantum system type, timing parameters, etc.). These are designed to be called from within python code.|
|`hamiltonians.jl`|Exemplary implementations of Hamiltonians as matrix product operators.|
|`sitetypes.jl`|User defined siteypes, states and operators additional to the ones defined in **ITensors**.|
|`utils.jl`|Helper functions used throughout the module.|