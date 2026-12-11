# Included by reproduce.jl; compare the current test truth with the fixed calibration CDF.
include(joinpath(@__DIR__,"../../src/metrics/climatology.jl"))
function reproduce_climatology(id)
 a=case_inputs(id);base=a.spec["base_tau"];off=a.spec["training_prefix_length"];origin=a.spec["sync_len"]+1
 raw=JLD2.load(joinpath(ro_dir(id),"test_physical.jld2"),"traj");Y=(raw[:,off+origin+1:off+origin+200base].-a.mu)./a.sd
 D=size(Y,1);scores=zeros(200);dispersion=0.;stride=max(1,base÷20)
 for d in 1:D
  f=prepare_distribution(view(a.target,d,:));dispersion+=f.dispersion/D
  for b in 1:200;scores[b]+=mean(score_distribution(f,Y[d,(b-1)*base+t]) for t in 1:stride:base)/D;end
 end
 out=joinpath(ro_dir(id),"climatology");mkpath(out)
 paper1_csv(joinpath(out,"climatology.csv"),[(system=id,base_index=b,calibration_cdf_crps=scores[b],expected_iid300_crps=scores[b]+dispersion/300) for b in 1:200])
 old=control_csv(joinpath(@__DIR__,"../../data/evidence/climatology",id,"climatology.csv"))
 @assert maximum(abs(control_num(old[b][:calibration_cdf_crps])-scores[b]) for b in 1:200)<1e-12
 println("CLIMATOLOGY_REPRODUCED ",id)
end
reproduce_climatology(id)
