# Auxiliary QG/Thomas reference used in Table A4; selection losses are not changed.
function reproduce_dimension_reference(id)
 id in ["rp20","thomas16"]||error("Other cases use their original calibration reference")
 a=case_inputs(id);d=dy_data(a);X=hcat(d.fit,d.check);rng=MersenneTwister(2026120407);L=a.spec["base_tau"];rows=NamedTuple[]
 for draw in 1:512
  starts=ResyncV4Metrics.reference_starts(rng,size(X,2),L,300);starts===nothing&&error("Insufficient disjoint calibration windows")
  A=cat([X[:,s:s+L-1] for s in starts]...;dims=3)
  q=ResyncV4Metrics.trajectory_dimension(A;samples=64,constant_tol=1e-10)
  push!(rows,(draw,effective_dimension=q.effective_dimension,n_eligible=q.n_eligible,excluded_constant=q.excluded_constant))
 end
 out=joinpath(ro_dir(id),"dimension_reference");mkpath(out);file=joinpath(out,"dimension_reference_draws.csv");paper1_csv(file,rows)
 expected=joinpath(@__DIR__,"../../data/evidence/auxiliary_reference",id,"dimension_reference_draws.csv")
 @assert read(file)==read(expected)
 println("DIMENSION_REFERENCE_EXACT ",id)
end
reproduce_dimension_reference(id)
