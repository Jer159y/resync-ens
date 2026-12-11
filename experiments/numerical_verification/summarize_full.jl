# Postprocessing only; no new integration, training, model selection or corrections.
include("../paper/common.jl")
root=abspath(ENV["NUMERICAL_REFINEMENT_RESULTS"])
rows=NamedTuple[];coordinates=NamedTuple[]
for id in ["duffing","cdv","ks200","rp20","thomas16"]
    a=case_inputs(id);dir=joinpath(root,id);meta=TOML.parsefile(joinpath(dir,"complete.toml"));meta["status"]=="complete"||error("Incomplete case")
    labels=id=="ks200" ? ["h","h2","h4","N128","N256","dealiased64"] : ["h","h2","h4"]
    F=JLD2.load(joinpath(dir,"h4.jld2"),"traj");D,n=size(F)
    pairs=[(label,"h4") for label in labels if label!="h4"]
    id=="ks200" && append!(pairs,[("h4","N256"),("N128","N256"),("dealiased64","N256")])
    for (left,right) in pairs
        A=JLD2.load(joinpath(dir,left*".jld2"),"traj");B=right=="h4" ? F : JLD2.load(joinpath(dir,right*".jld2"),"traj")
        for (scope,ii) in [("full_200_base",1:n),("first_100_base",1:n÷2),("last_100_base",n÷2+1:n)]
            Z=A[:,ii]./a.sd;Q=B[:,ii]./a.sd
            ww=[ResyncV4Metrics.marginal_w1(reshape(Z[d:d,:],1,length(ii),1),Q[d:d,:]) for d in 1:D]
            push!(rows,(case=id,left,right,scope,n_saved=length(ii),mean_marginal_w1=mean(ww)))
            if scope=="full_200_base"
                for d in 1:D;push!(coordinates,(case=id,left,right,coordinate=d,marginal_w1=ww[d]));end
            end
        end
    end
    Z=F[:,1:n÷2]./a.sd;Q=F[:,n÷2+1:n]./a.sd
    push!(rows,(case=id,left="h4_first_half",right="h4_last_half",scope="disjoint_100_base_halves",n_saved=n÷2,
        mean_marginal_w1=ResyncV4Metrics.marginal_w1(reshape(Z,D,n÷2,1),Q)))
    paper1_csv(joinpath(root,"full_period_distribution_comparisons.csv"),rows)
    paper1_csv(joinpath(root,"full_period_coordinate_distances.csv"),coordinates)
end
scheme_toml(joinpath(root,"full_period_analysis.toml"),Dict("status"=>"complete","source_sha256"=>scheme_sha(@__FILE__),"new_integration"=>false,
    "reference_h4_is_exact_truth"=>false,"half_period_comparison_is_error_floor"=>false,"physical_starts_per_case"=>1))
