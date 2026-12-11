# Reproduction-only loader: no historical sweeps, messaging, GUI or original workspace.
ENV["HEADLESS"]="true"
using SHA,TOML,Dates,DelimitedFiles,Serialization,SparseArrays
include(joinpath(@__DIR__,"engine/resync_engine.jl"))
include(joinpath(@__DIR__,"systems/system_specs.jl"))
include("io/csv_writer.jl")
include("systems/physics_helpers.jl")
include("systems/quick_highdim_systems.jl")
include(joinpath(@__DIR__,"systems/low_order_qg.jl"))
include("systems/highdim_physics.jl")
include("metrics/resync_v4_evaluator.jl")
include("selection/resync_v4_calibration.jl")
include("selection/resync_v4_bo.jl")
include("engine/resync_v4_operational.jl")
using .ResyncV4Metrics,.ResyncV4Evaluator
BLAS.set_num_threads(1)
