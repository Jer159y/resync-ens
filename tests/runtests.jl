# Actual numerical metrics, streaming evaluation, calibration, search and assignment contracts.
for name in ["resync_v4_metrics.jl","resync_v4_evaluator.jl","resync_v4_calibration.jl","resync_v4_bo.jl"]
 run(`$(Base.julia_cmd()) --project=$(dirname(@__DIR__)) --startup-file=no $(joinpath(@__DIR__,name))`)
end
include(joinpath(@__DIR__,"../experiments/paper/physicad_core.jl"))
# Assignment exceptions are defined by the scoring/rollout layer.
include(joinpath(@__DIR__,"../src/bootstrap.jl"))
include("assignment_tests.jl")
