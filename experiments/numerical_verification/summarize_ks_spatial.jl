include("../paper/common.jl")
root=abspath(ENV["NUMERICAL_REFINEMENT_RESULTS"]);a=case_inputs("ks200");dir=joinpath(root,"ks200")
labels=["h4","N128","N256","dealiased64"];n=round(Int,a.spec["base_tau"]/8)
Z=Dict(l=>JLD2.load(joinpath(dir,l*".jld2"),"traj")[:,1:n]./a.sd for l in labels)
rows=NamedTuple[]
for (left,right) in [("h4","N128"),("h4","N256"),("N128","N256"),("h4","dealiased64")],j in 1:n
    push!(rows,(left,right,lead_steps=j,normalized_RMS=sqrt(mean(abs2,Z[left][:,j].-Z[right][:,j]))))
end
paper1_csv(joinpath(root,"KS_short_spatial_comparisons.csv"),rows)
x0=JLD2.load(joinpath(dir,"h4.jld2"),"initial_state");N=length(x0);alternating=[(-1.)^(j-1) for j in 1:N]
initial_amplitude=dot(x0,alternating)/N
X=JLD2.load(joinpath(dir,"h4.jld2"),"traj")[:,1:n];Y=JLD2.load(joinpath(dir,"N128.jld2"),"traj")[:,1:n]
nyquist=NamedTuple[]
for j in 1:n
    delta=X[:,j].-Y[:,j];component=dot(delta,alternating)/N
    push!(nyquist,(lead_steps=j,initial_nyquist_amplitude=initial_amplitude,
        difference_nyquist_amplitude=component,normalized_total_RMS=sqrt(mean(abs2,delta./a.sd)),
        normalized_RMS_after_removing_nyquist=sqrt(mean(abs2,(delta.-component.*alternating)./a.sd))))
end
paper1_csv(joinpath(root,"KS_nyquist_component_check.csv"),nyquist)
