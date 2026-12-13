# Writes the NetCDF files that the Python tests read, with Oceananigans itself.
#
#     julia --project=tests tests/make_netcdf.jl            # every simulation
#     julia --project=tests tests/make_netcdf.jl ppn nnn    # some of them
#
# The files go to tests/data/, one per case of the case table in
# tests/test_oceananigans_output.py, and named after it. Each simulation below writes the
# files of one or more cases. Besides the model's fields, most files hold quantities that
# Oceananigans computes from them (derivatives, interpolations, an average and an
# integral), which the tests compare with what xgcm computes from the same fields.

using Oceananigans
using Oceananigans.Grids: topology, MutableVerticalDiscretization
using NCDatasets
using Dates: DateTime

const output_dir = joinpath(@__DIR__, "data")

# Different sizes in x, y and z, so that a test that mixes up two dimensions fails
const Nx, Ny, Nz = 8, 6, 4

# Faces of a stretched coordinate between `a` and `b`, finer near both ends
stretched_faces(a, b, N) = [a + (b - a) * (1 - cospi(i / N)) / 2 for i in 0:N]

# Initial conditions in a domain that spans (0, 1) in x and y and (-1, 0) in z
u₀(x, y, z) = 0.1 * cospi(2y) * (1 + z)
v₀(x, y, z) = 0.1 * sinpi(2x)
w₀(x, y, z) = 0.01 * sinpi(2x) * cospi(2y)
c₀(x, y, z) = sinpi(2x) * cospi(2y) + x * y + z^2

# Sets the initial conditions, stretched over `domain`. A hydrostatic model computes w.
function set_initial_conditions!(model; domain = ((0, 1), (0, 1), (-1, 0)))
    (x₀, x₁), (y₀, y₁), (z₀, z₁) = domain
    stretched(f) = (x, y, z) -> f((x - x₀) / (x₁ - x₀), (y - y₀) / (y₁ - y₀), (z - z₁) / (z₁ - z₀))
    on_grid(f) = without_flat_coordinates(stretched(f), model.grid)

    initial_conditions = (u = on_grid(u₀), v = on_grid(v₀), c = on_grid(c₀))
    if model isa NonhydrostaticModel
        initial_conditions = merge(initial_conditions, (; w = on_grid(w₀)))
    end

    set!(model; initial_conditions...)
    return nothing
end

# `set!` calls a function of the coordinates of the axes that aren't flat only
function without_flat_coordinates(f, grid)
    flat = map(T -> T == Flat, topology(grid))
    flat == (false, false, false) && return f
    flat == (false, true, false) && return (x, z) -> f(x, 0, z)
    flat == (false, false, true) && return (x, y) -> f(x, y, 0)
    flat == (true, true, false) && return z -> f(0, 0, z)
    error("No initial conditions for a grid with topology $(topology(grid))")
end

"""
The model's fields, and quantities that Oceananigans computes from them along each axis
that isn't flat. The tests compare the latter with what xgcm computes from the former.
"""
function fields_and_diagnostics(model)
    u, v, w = model.velocities
    c = model.tracers.c
    TX, TY, TZ = topology(model.grid)
    outputs = Dict{Symbol, Any}(:u => u, :v => v, :w => w, :c => c)

    if TX != Flat
        outputs[:dcdx] = ∂x(c)   # from cell centers to faces
        outputs[:dudx] = ∂x(u)   # from faces to cell centers
        outputs[:c_interp_x] = @at (Face, Center, Center) c
    end
    if TY != Flat
        outputs[:dcdy] = ∂y(c)
        outputs[:dvdy] = ∂y(v)
        outputs[:c_interp_y] = @at (Center, Face, Center) c
    end
    if TZ != Flat
        outputs[:dcdz] = ∂z(c)
        outputs[:dwdz] = ∂z(w)
        outputs[:c_interp_z] = @at (Center, Center, Face) c
    end

    horizontal = Tuple(d for (d, T) in zip((1, 2), (TX, TY)) if T != Flat)
    isempty(horizontal) || (outputs[:c_mean_h] = Average(c, dims=horizontal))

    not_flat = Tuple(d for (d, T) in enumerate((TX, TY, TZ)) if T != Flat)
    outputs[:c_integral] = Integral(c, dims=not_flat)

    return NamedTuple(outputs)
end

"""
Runs a `Model` on `grid` for two time steps, and writes the output of each writer in
`writers`, a list of `case => function (model, filepath) -> writer`.
"""
function simulate(grid, writers; Model = NonhydrostaticModel, domain = ((0, 1), (0, 1), (-1, 0)), model_kwargs...)
    model = Model(grid; tracers = :c, model_kwargs...)
    set_initial_conditions!(model; domain)
    simulation = Simulation(model; Δt = 1e-2, stop_iteration = 2, verbose = false)

    for (case, writer) in writers
        filepath = joinpath(output_dir, case * ".nc")
        simulation.output_writers[Symbol(case)] = writer(model, filepath)
    end

    run!(simulation)
    return nothing
end

# The fields and the quantities computed from them, every time step. Other writers adapt it.
fields_writer(model, filepath; outputs = fields_and_diagnostics(model), kwargs...) =
    NetCDFWriter(model, outputs;
                 filename = filepath,
                 schedule = IterationInterval(1),
                 array_type = Array{Float64},
                 overwrite_files = true,
                 kwargs...)

velocities_and_tracer(model) = merge(model.velocities, model.tracers)

#####
##### Simulations
#####

# Periodic in x and y and bounded in z, the most common setup, with a stretched z. Besides
# the fields, this simulation writes most variants of the output: slices, averages,
# windowed fields, halos, particles, Float32, function outputs and split files.
function ppn()
    grid = RectilinearGrid(size = (Nx, Ny, Nz),
                           x = (0, 1), y = (0, 1), z = stretched_faces(-1, 0, Nz),
                           topology = (Periodic, Periodic, Bounded))

    particles = LagrangianParticles(x = [0.1, 0.4, 0.7], y = [0.2, 0.5, 0.8], z = [-0.8, -0.5, -0.2])

    xᶜ = xnodes(grid, Center())
    zᶜ = znodes(grid, Center())

    function_outputs = (; scalar = model -> model.clock.time^2,
                          profile = model -> model.clock.time .* zᶜ,
                          slice = model -> [model.clock.time * xᶜ[i] * j for i in 1:Nx, j in 1:Ny])
    function_dimensions = Dict("scalar" => (), "profile" => ("z_aac",), "slice" => ("x_caa", "y_aca"))

    simulate(grid, [
        "ppn" => fields_writer,
        "ppn_float32" => (model, filepath) -> fields_writer(model, filepath; array_type = Array{Float32}),
        "ppn_no_metrics" => (model, filepath) -> fields_writer(model, filepath; outputs = velocities_and_tracer(model), include_grid_metrics = false),
        "ppn_xy_slice" => (model, filepath) -> fields_writer(model, filepath; outputs = velocities_and_tracer(model), indices = (:, :, Nz)),
        "ppn_xz_slice" => (model, filepath) -> fields_writer(model, filepath; outputs = velocities_and_tracer(model), indices = (:, 2, :)),
        "ppn_halos" => (model, filepath) -> fields_writer(model, filepath; outputs = velocities_and_tracer(model), with_halos = true),
        "ppn_averages" => (model, filepath) -> fields_writer(model, filepath;
            outputs = (; c_x = Average(model.tracers.c, dims=1),
                         c_xy = Average(model.tracers.c, dims=(1, 2)),
                         c_xyz = Average(model.tracers.c),
                         u_y = Average(model.velocities.u, dims=2))),
        "ppn_windowed" => (model, filepath) -> fields_writer(model, filepath;
            outputs = (; c = model.tracers.c,
                         u = model.velocities.u,
                         c_window = view(model.tracers.c, :, :, 2:3),
                         u_window = view(model.velocities.u, 2:5, :, :))),
        "ppn_time_averaged" => (model, filepath) -> fields_writer(model, filepath;
            outputs = velocities_and_tracer(model),
            schedule = AveragedTimeInterval(2e-2, window = 2e-2)),
        "ppn_particles" => (model, filepath) -> fields_writer(model, filepath;
            outputs = (; particles = model.particles, c = model.tracers.c)),
        "ppn_functions" => (model, filepath) -> fields_writer(model, filepath;
            outputs = function_outputs, dimensions = function_dimensions),
        # Written to ppn_split_part1.nc (the first two times) and ppn_split_part2.nc (the last)
        "ppn_split" => (model, filepath) -> fields_writer(model, filepath;
            outputs = velocities_and_tracer(model),
            file_splitting = TimeInterval(1.5e-2)),
        # Output on other grids, through the same model
        "ppn_immersed_boundary" => (model, filepath) -> fields_writer(model, filepath;
            outputs = immersed_boundary_fields(grid)),
        "unsupported_two_grids" => (model, filepath) -> fields_writer(model, filepath;
            outputs = (; c = model.tracers.c, c_coarse = coarse_field(grid))),
        "unsupported_tripolar" => (model, filepath) -> fields_writer(model, filepath;
            outputs = (; c = CenterField(TripolarGrid(size = (Nx, Ny, Nz), z = (-1, 0), southernmost_latitude = -60)))),
        "unsupported_dimension_names" => (model, filepath) -> fields_writer(model, filepath;
            outputs = velocities_and_tracer(model),
            dimension_name_generator = center_and_face_dimension_name),
    ]; particles)
end

# Fields on a grid with a GridFittedBoundary (a mask), which an immersed boundary grid adds to the output
function immersed_boundary_fields(underlying_grid)
    grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBoundary((x, y, z) -> z < -0.8 + 0.4x))
    c = CenterField(grid)
    u = XFaceField(grid)
    set!(c, (x, y, z) -> x + y + z)
    set!(u, (x, y, z) -> x * z)
    return (; c, u)
end

function coarse_field(grid)
    coarse_grid = RectilinearGrid(size = (Nx ÷ 2, Ny ÷ 2, Nz ÷ 2), x = (0, 1), y = (0, 1), z = (-1, 0),
                                  topology = (Periodic, Periodic, Bounded))
    return CenterField(coarse_grid)
end

# Dimensions named the way Oceananigans named them before the trilocation names: xC, xF, ...
function center_and_face_dimension_name(name, grid, LX, LY, LZ, dimension)
    location = dimension == Val(:x) ? LX : dimension == Val(:y) ? LY : LZ
    isnothing(location) && return ""
    return name * (location isa Face ? "F" : "C")
end

# Bounded in every direction, with a stretched x
function nnn()
    grid = RectilinearGrid(size = (Nx, Ny, Nz),
                           x = stretched_faces(0, 1, Nx), y = (0, 1), z = (-1, 0),
                           topology = (Bounded, Bounded, Bounded))
    simulate(grid, ["nnn" => fields_writer])
end

# Flat in y: an x-z model
function xz()
    grid = RectilinearGrid(size = (Nx, Nz), x = (0, 1), z = stretched_faces(-1, 0, Nz),
                           topology = (Periodic, Flat, Bounded))
    simulate(grid, ["xz" => fields_writer])
end

# Flat in z: an x-y model
function xy()
    grid = RectilinearGrid(size = (Nx, Ny), x = (0, 1), y = (0, 1),
                           topology = (Periodic, Periodic, Flat))
    simulate(grid, ["xy" => fields_writer])
end

# Flat in x and y: a column
function column()
    grid = RectilinearGrid(size = Nz, z = stretched_faces(-1, 0, Nz),
                           topology = (Flat, Flat, Bounded))
    simulate(grid, ["column" => fields_writer])
end

# A bottom that rises toward positive x, with a GridFittedBottom
function immersed_bottom()
    underlying_grid = RectilinearGrid(size = (Nx, Ny, Nz),
                                      x = (0, 1), y = (0, 1), z = stretched_faces(-1, 0, Nz),
                                      topology = (Periodic, Periodic, Bounded))
    grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom((x, y) -> -0.9 + 0.5x))
    simulate(grid, ["immersed_bottom" => fields_writer])
end

# A clock that keeps dates, so that the time is written as dates
function datetime()
    grid = RectilinearGrid(size = (Nx, Ny, Nz), x = (0, 1), y = (0, 1), z = (-1, 0),
                           topology = (Periodic, Periodic, Bounded))
    simulate(grid, ["datetime" => (model, filepath) -> fields_writer(model, filepath; outputs = velocities_and_tracer(model))];
             clock = Clock(time = DateTime(2020, 1, 1)))
end

# A regional LatitudeLongitudeGrid, with a stretched z
function latlon()
    longitude, latitude, z = (-10, 10), (20, 35), (-100, 0)
    grid = LatitudeLongitudeGrid(; size = (Nx, Ny, Nz), longitude, latitude, z = stretched_faces(z..., Nz),
                                 topology = (Bounded, Bounded, Bounded))
    simulate(grid, ["latlon" => fields_writer]; Model = HydrostaticFreeSurfaceModel, domain = (longitude, latitude, z))
end

# A LatitudeLongitudeGrid around the globe, periodic in longitude, with its free surface
function latlon_periodic()
    longitude, latitude, z = (0, 360), (-60, 60), (-100, 0)
    grid = LatitudeLongitudeGrid(; size = (Nx, Ny, Nz), longitude, latitude, z,
                                 topology = (Periodic, Bounded, Bounded))
    writer(model, filepath) = fields_writer(model, filepath;
        outputs = merge(fields_and_diagnostics(model), (; η = model.free_surface.displacement)))
    simulate(grid, ["latlon_periodic" => writer]; Model = HydrostaticFreeSurfaceModel, domain = (longitude, latitude, z))
end

# A vertical coordinate that moves with the free surface (z-star): the files hold the
# reference coordinate r, which is the height where the free surface is at rest.
function zstar()
    grid = RectilinearGrid(size = (Nx, Ny, Nz),
                           x = (0, 1), y = (0, 1), z = MutableVerticalDiscretization(stretched_faces(-1, 0, Nz)),
                           topology = (Periodic, Periodic, Bounded))
    writer(model, filepath) = fields_writer(model, filepath;
        outputs = merge(fields_and_diagnostics(model), (; η = model.free_surface.displacement)))
    simulate(grid, ["zstar" => writer]; Model = HydrostaticFreeSurfaceModel,
             free_surface = SplitExplicitFreeSurface(grid; substeps = 10), vertical_coordinate = ZStarCoordinate())
end

const simulations = Dict("ppn" => ppn, "nnn" => nnn, "xz" => xz, "xy" => xy, "column" => column,
                         "immersed_bottom" => immersed_bottom, "datetime" => datetime,
                         "latlon" => latlon, "latlon_periodic" => latlon_periodic, "zstar" => zstar)

#####
##### Write the files
#####

names = isempty(ARGS) ? sort(collect(keys(simulations))) : ARGS
unknown = setdiff(names, keys(simulations))
isempty(unknown) || error("Unknown simulations $(unknown). The simulations are $(sort(collect(keys(simulations)))).")

mkpath(output_dir)

for name in names
    @info "Writing the output of simulation $name"
    @time simulations[name]()
end
