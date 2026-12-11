include(joinpath(@__DIR__,"../../src/metrics/segment_dynamics.jl"))
using .ResyncSegmentDynamics
const DY=TOML.parsefile(joinpath(@__DIR__,"../../configs/paper/segment_dynamics.toml"))
const DYSEED=DY["seed"]
function dy_csv(path,rows)
    isempty(rows)&&return
    paper1_csv(path*".tmp",rows);mv(path*".tmp",path;force=true)
end
dy_rng(case,event,purpose)=MersenneTwister(DYSEED+100_003findfirst(==(case),DY["cases"])+1009event+17purpose)
function dy_data(a)
    path=joinpath(a.root,"calibration_partitions.jld2")
    isfile(path)||error("Missing calibration partitions: fetch the input release")
    q=JLD2.load(path)
    (;fit=q["fit"],check=q["check"],fit_first=q["fit_first"],check_first=q["check_first"],phase=q["phase"],transient=q["transient"],path)
end

function dy_recipe(a,data)
    sel=TOML.parsefile(joinpath(ro_dir(a.id),"selection.toml"));T=sel["multiplier"]*a.spec["base_tau"]
    N=a.spec["members"];q=DY["samples_per_member"]
    starts=window_starts(dy_rng(a.id,0,1),size(data.fit,2),T,N)
    lags=eligible_lags(a.spec["base_tau"],T,DY["lag_fractions_of_base"],DY["minimum_pairs_per_member"])
    dirs=Dict(l=>projections((l==0 ? 1 : 2)*size(data.fit,1),DY["projection_count"],DYSEED+13l) for l in [0;[v.lag for v in lags if v.eligible]])
    (;sel,T,N,q,starts,lags,dirs)
end
function dy_reference(data,recipe,feature,case,event,lag;shuffle=false,check_starts=nothing)
    pool=check_starts===nothing ? data.fit : data.check
    starts=check_starts===nothing ? recipe.starts[1:feature.n_members] : check_starts
    first=check_starts===nothing ? data.fit_first : data.check_first
    reference_features(pool,starts,recipe.T,lag,recipe.q;rng=dy_rng(case,event,10+lag),
        phases=feature.phases,phase_step=data.phase,first_index=first,bins=DY["forcing_phase_bins"],shuffle)
end
function dy_calibrate(a,out)
    mkpath(out);data=dy_data(a);r=dy_recipe(a,data);rows=NamedTuple[]
    for n in [r.N],draw in 1:DY["reference_check_draws"]
        starts=window_starts(dy_rng(a.id,draw,20+n),size(data.check,2),r.T,n)
        # Check windows remain separate from the fixed-reference partition.
        A=cat([data.check[:,s:s+r.T-1] for s in starts]...;dims=3)
        for lag in sort(collect(keys(r.dirs)))
            f=sampled_features(A,lag,r.q)
            if data.phase!=0
                f=(;f...,phases=reshape([(data.check_first+s+t-2)*data.phase for t in unique(round.(Int,range(1,r.T-lag;length=r.q))),s in starts],r.q,n))
            end
            ref=dy_reference(data,r,f,a.id,draw,lag)
            shuffled=dy_reference(data,r,f,a.id,draw,lag;shuffle=true,check_starts=starts)
            push!(rows,(n_members=n,draw,lag,reference_distance=sliced_w1(f.X,ref,r.dirs[lag]),
                shuffled_distance=sliced_w1(shuffled,ref,r.dirs[lag]),n_points=size(f.X,2)))
        end
    end
    dy_csv(joinpath(out,"reference_draws.csv"),rows)
    summaries=NamedTuple[]
    for n in [r.N],lag in sort(collect(keys(r.dirs)))
        v=filter(x->x.n_members==n&&x.lag==lag,rows);d=[x.reference_distance for x in v];sh=[x.shuffled_distance for x in v]
        push!(summaries,(n_members=n,lag,n_draws=length(v),q05=quantile(d,.05),median=median(d),q95=quantile(d,.95),
            shuffled_median=median(sh),shuffle_exceeds_reference_median=median(sh)>median(d),
            interpretation="conditional_reference_draw_range_not_confidence_interval"))
    end
    dy_csv(joinpath(out,"reference_summary.csv"),summaries)
    scheme_toml(joinpath(out,"complete.toml"),Dict("status"=>"complete","version"=>DY["version"],"case"=>a.id,
        "source_calibration_sha256"=>scheme_sha(data.path),"config_sha256"=>scheme_sha(joinpath(@__DIR__,"../../configs/paper/segment_dynamics.toml")),
        "calibration_fit_first"=>data.fit_first,"calibration_check_first"=>data.check_first,
        "phase_step"=>data.phase,"phase_bins"=>DY["forcing_phase_bins"],"phase_rule"=>"nominal saved-time forcing phase, binned start-phase matching; not exact phase-conditional calibration",
        "lag_steps"=>[x.lag for x in r.lags],"lag_eligible"=>[x.eligible for x in r.lags],"segment_steps"=>r.T,
        "projection_count"=>DY["projection_count"],"samples_per_member"=>r.q,"reference_draws"=>DY["reference_check_draws"],
        "raw_saved"=>false,"designed_after_primary_results"=>true,"scope"=>DY["scope"]));nothing
end
