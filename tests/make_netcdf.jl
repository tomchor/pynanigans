# Writes the NetCDF files that the Python tests read, with Oceananigans itself.
#
#     julia --project=tests tests/make_netcdf.jl            # every simulation
#     julia --project=tests tests/make_netcdf.jl ppn nnn    # some of them
#
# The files go to tests/data/, one per case of the case table in
# tests/test_oceananigans_output.py, and named after it. Each simulation below writes the
# files of one or more cases. Besides the model's fields, the files hold quantities that
# Oceananigans computes from them (derivatives, an interpolation, an average and an
# integral), which the tests compare with what xgcm computes from the same fields.

using Oceananigans
using NCDatasets

const output_dir = joinpath(@__DIR__, "data")

# Different sizes in x, y and z, so that a test that mixes up two dimensions fails
const Nx, Ny, Nz = 8, 6, 4

# Faces of a stretched coordinate between `a` and `b`, finer near both ends
stretched_faces(a, b, N) = [a + (b - a) * (1 - cospi(i / N)) / 2 for i in 0:N]

function set_initial_conditions!(model)
    Lx, Ly, Lz = 1, 1, 1
    set!(model,
         u = (x, y, z) -> 0.1 * cospi(2y / Ly) * (1 + z / Lz),
         v = (x, y, z) -> 0.1 * sinpi(2x / Lx),
         w = (x, y, z) -> 0.01 * sinpi(2x / Lx) * cospi(2y / Ly),
         c = (x, y, z) -> sinpi(2x / Lx) * cospi(2y / Ly) + x * y + z^2)
    return nothing
end

"""
The model's fields, and quantities that Oceananigans computes from them. The tests compare
the latter with what xgcm computes from the former.
"""
function fields_and_diagnostics(model)
    u, v, w = model.velocities
    c = model.tracers.c

    return (; u, v, w, c,
            dcdx = ∂x(c), dcdy = ∂y(c), dcdz = ∂z(c),   # from cell centers to faces
            dudx = ∂x(u), dvdy = ∂y(v), dwdz = ∂z(w),   # from faces to cell centers
            c_interp_x = @at((Face, Center, Center), c),
            c_mean_xy = Average(c, dims=(1, 2)),
            c_integral = Integral(c))
end

"""
Runs a nonhydrostatic model on `grid` for two time steps, and writes the output of each
writer in `writers`, a list of `case => function (model, filepath) -> writer`.
"""
function simulate(grid, writers)
    model = NonhydrostaticModel(grid; tracers = :c)
    set_initial_conditions!(model)
    simulation = Simulation(model; Δt = 1e-2, stop_iteration = 2, verbose = false)

    for (case, writer) in writers
        filepath = joinpath(output_dir, case * ".nc")
        simulation.output_writers[Symbol(case)] = writer(model, filepath)
    end

    run!(simulation)
    return nothing
end

fields_writer(model, filepath) =
    NetCDFWriter(model, fields_and_diagnostics(model);
                 filename = filepath,
                 schedule = IterationInterval(1),
                 array_type = Array{Float64},
                 overwrite_files = true)

#####
##### Simulations
#####

# Periodic in x and y and bounded in z, the most common setup, with a stretched z
function ppn()
    grid = RectilinearGrid(size = (Nx, Ny, Nz),
                           x = (0, 1), y = (0, 1), z = stretched_faces(-1, 0, Nz),
                           topology = (Periodic, Periodic, Bounded))
    simulate(grid, ["ppn" => fields_writer])
end

# Bounded in every direction, with a stretched x
function nnn()
    grid = RectilinearGrid(size = (Nx, Ny, Nz),
                           x = stretched_faces(0, 1, Nx), y = (0, 1), z = (-1, 0),
                           topology = (Bounded, Bounded, Bounded))
    simulate(grid, ["nnn" => fields_writer])
end

const simulations = Dict("ppn" => ppn, "nnn" => nnn)

#####
##### Write the files
#####

names = isempty(ARGS) ? sort(collect(keys(simulations))) : ARGS
unknown = setdiff(names, keys(simulations))
isempty(unknown) || error("Unknown simulations $(unknown). The simulations are $(sort(collect(keys(simulations)))).")

mkpath(output_dir)

for name in names
    @info "Writing the output of simulation $name"
    simulations[name]()
end
