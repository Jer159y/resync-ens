# Only this entry point is executed by the new frozen runtime.
include("policy_engine.jl")
const RP=TOML.parsefile(joinpath(@__DIR__,"../../configs/paper/protocol.toml"))
const RR=PDROOT
const RO_CHECKED_INPUTS=Set{String}()

function ro_status(phase;kwargs...)
    scheme_toml(joinpath(RR,"progress.toml"),Dict("phase"=>phase,"updated_utc"=>string(now(UTC)),
        "method_version"=>RP["version"],(string(k)=>v for (k,v) in kwargs)...))
end
function ro_freeze(path,d)
    if isfile(path)
        TOML.parsefile(path)==d || error("Frozen record changed: $path")
    else
        scheme_toml(path,d)
    end
end
ro_dir(id)=joinpath(RR,"cases",id)
include("random_dynamics.jl")
function ro_inputs(id;role="validation",k=0)
    a=case_inputs(id);spec=deepcopy(a.spec)
    spec["evaluation_role"]=role;spec["diagnostic_k"]=k
    spec["design"]["donor"]="random"
    if !(id in RO_CHECKED_INPUTS)
        files=[joinpath(a.root,f) for f in ["training.jld2","target.jld2","reference.toml","config.toml","case.toml","recorded_data_manifest.toml"]]
        append!(files,[_ckpt_member_path(a.bank,j) for j in 1:450])
        ro_freeze(joinpath(ro_dir(id),"input_hashes.toml"),Dict("method_version"=>RP["version"],
            "reused_donor_independent_inputs"=>true,"sha256"=>Dict(f=>scheme_sha(f) for f in files)))
        push!(RO_CHECKED_INPUTS,id)
    end
    (;a...,spec)
end
function ro_generate(a,role;bases=200)
    root=ro_dir(a.id);mkpath(root)
    path=joinpath(root,role*"_physical.jld2");seed=RP["fresh_physical_seeds"][a.id*"_"*role]
    base=a.spec["base_tau"];sync=a.spec["sync_len"]
    origins=role=="validation" ? [sync+1,2sync+1+60base] : [sync+1]
    n=last(origins)+(role=="validation" ? 40 : bases)*base
    freeze=role=="test" ? scheme_sha(joinpath(RR,"all_selections_frozen.toml")) : "not_applicable"
    archived=joinpath(INPUT_ROOT,"physical",a.id,role*"_physical.jld2")
    if !isfile(path) && isfile(archived)
        cp(archived,path)
    end
    if !isfile(path)
        ro_status("generating_"*role;system=a.id,physical_seed=seed)
        prefix=JLD2.load(joinpath(a.root,"training.jld2"),"traj")
        size(prefix,2)==a.spec["training_prefix_length"] || error("Training prefix changed")
        fresh=haskey(a.spec,"physics") ? highdim_fresh(a.cfg,n,seed,a.spec["physics"]) : scheme_fresh(a.cfg,n,seed,a.spec["physical_design"])
        size(fresh,2)==n && all(isfinite,fresh) || error("Invalid physical data")
        atomic_save(path;traj=hcat(prefix,fresh),physical_seed=seed,selection_freeze_sha256=freeze)
    end
    JLD2.load(path,"physical_seed")==seed || error("Physical seed changed")
    JLD2.load(path,"selection_freeze_sha256")==freeze || error("Test data not bound to selection freeze")
    ro_freeze(joinpath(root,role*"_data.toml"),Dict("sha256"=>scheme_sha(path),"physical_seed"=>seed,
        "origins"=>origins,"fresh_length"=>n,"training_prefix_sha256"=>scheme_sha(joinpath(a.root,"training.jld2")),
        "selection_freeze_sha256"=>freeze,"previously_inspected_data_reused"=>false))
    path,origins
end
function ro_context(a,file,origin;bases,m,bank=a.bank,bankseed=1234,cohortfile=nothing)
    cfg=deepcopy(a.cfg);cfg["system"]["data_file"]=file
    sync=min(a.spec["sync_len"],origin-1);base=a.spec["base_tau"]
    cohortfile===nothing && (cohortfile=joinpath(ro_dir(a.id),"cohorts",basename(file)*"_origin$origin.toml"))
    function build(mult)
        dir=joinpath(RR,"contexts",a.id,"origin$(origin)_m$(mult)_bank$(bankseed)");mkpath(dir)
        build_resync_context(sys_from_config(cfg,file);n_ensemble=450,τ=mult*base,n_segments=bases÷mult,
            checkpoint_dir=bank,seed_start=bankseed,log_dir=dir,log_name="context",test_offset=origin,sync_len=sync,need_geometry=false)
    end
    if isfile(cohortfile)
        rec=TOML.parsefile(cohortfile)
        rec["physical_sha256"]==scheme_sha(file) || error("Cohort/data mismatch")
        ids=rec["member_ids"];ctx=subset_context(build(m),ids)
    else
        allctx=build(1);ids,info=refill_until_clean(allctx,300,:feature_distance_from_centroid;p=.1,random_seed=777)
        info.converged || error("Initial refill failed; no seed substitution")
        scheme_toml(cohortfile,Dict("member_ids"=>ids,"physical_sha256"=>scheme_sha(file),"warmup_samples"=>sync,
            "bank_seed"=>bankseed,"reserve_cap"=>450,"reserve_used"=>info.reserve_used,"converged"=>true,
            "model_sha256"=>[scheme_sha(_ckpt_member_path(bank,i)) for i in ids]))
        if m==1
            ctx=subset_context(allctx,ids)
        else
            allctx=nothing;GC.gc();ctx=subset_context(build(m),ids)
        end
    end
    # Initialization excludes the first autonomous input; next truth is one saved step later.
    data=JLD2.load(file,"traj");off=a.spec["training_prefix_length"]
    maximum(abs.(ctx.x0.-(data[:,off+origin].-ctx.norm.mu)./ctx.norm.sd))<1e-10 || error("x0 alignment")
    maximum(abs.(ctx.truth[:,1].-(data[:,off+origin+1].-ctx.norm.mu)./ctx.norm.sd))<1e-10 || error("truth alignment")
    ctx
end
function ro_summary(out,record)
    valid=record["status"]=="complete"
    if valid
        row=only(control_csv(joinpath(out,"returned_summary.csv")))
        w=control_num(row[:w1]);s=control_num(row[:spread_loss])
        return (;valid=isfinite(w)&&isfinite(s),w1=w,spread_loss=s,firsthash=record["first_own_sha256"])
    end
    (;valid=false,w1=Inf,spread_loss=Inf,firsthash=get(record,"first_own_sha256",""))
end
function ro_trial(a,file,origins,c,firsthashes)
    rows=NamedTuple[]
    seeds=c.k==0 ? [0] : RP["selection"]["assignment_seeds"]
    for (oi,origin) in enumerate(origins),seed in seeds
        ro_status("bo";system=a.id,k=c.k,multiplier=c.multiplier,origin=oi,assignment_seed=seed)
        out=joinpath(ro_dir(a.id),"validation","k$(c.k)_m$(c.multiplier)","origin$(oi)_seed$(seed)")
        ctx=ro_context(a,file,origin;bases=40,m=c.multiplier)
        rec=pd_rollout(a,ctx,out;k=c.k,m=c.multiplier,donor="random",seed,
            replay=c.k==0 ? "none" : "full",boundary=c.k>0,record_copy=c.k>0)
        s=ro_summary(out,rec)
        if c.k==0
            firsthashes[oi]=s.firsthash
        elseif !isempty(s.firsthash)
            s.firsthash==firsthashes[oi] || error("Unpaired first own base")
        end
        push!(rows,(origin=oi,assignment_seed=seed,valid=s.valid,w1=s.w1,spread_loss=s.spread_loss))
        ctx=nothing;GC.gc()
    end
    paper1_csv(joinpath(ro_dir(a.id),"validation","k$(c.k)_m$(c.multiplier)","aggregate.csv"),rows)
    (;c...,valid=all(r.valid for r in rows),w1=mean(r.w1 for r in rows),spread_loss=mean(r.spread_loss for r in rows))
end
function ro_select(id)
    root=ro_dir(id);done=joinpath(root,"selection.toml");isfile(done)&&return
    a=ro_inputs(id);file,origins=ro_generate(a,"validation");firsthashes=Dict{Int,String}()
    baseline=ro_trial(a,file,origins,(k=0,multiplier=1),firsthashes)
    historyfile=joinpath(root,"history.jld2")
    history=isfile(historyfile) ? JLD2.load(historyfile,"history") : NamedTuple[merge(baseline,(trial=0,method="paired_baseline",weight=NaN,acquisition=NaN,feasibility=NaN))]
    if !ResyncV4BO.numeric(baseline)
        scheme_toml(done,Dict("status"=>"baseline_invalid_no_selection","test_eligible"=>false,"method_version"=>RP["version"]));return
    end
    floors=(max(a.reference["floor_w"],1e-12),max(a.reference["floor_s"],1e-12))
    scales=(max(baseline.w1,floors[1]),max(baseline.spread_loss,floors[2]))
    ro_freeze(joinpath(root,"scales.toml"),Dict("w1"=>scales[1],"spread_loss"=>scales[2],"floor_w"=>floors[1],"floor_s"=>floors[2]))
    domain=[(k=k,multiplier=m) for k in RP["selection"]["correction_counts"] for m in RP["selection"]["interval_multipliers"]]
    initial=[(k=x[1],multiplier=x[2]) for x in a.spec["bo"]["initial_design"]]
    while count(r->r.k>0,history)<12
        bo=a.spec["bo"];next=ResyncV4BO.next_candidate(history,domain,initial;scales,seed=bo["bo_seed"],
            feasibility_ell=bo["feasibility_length_scale"],explore_every=bo["exploration_every_acquisition_steps"])
        r=ro_trial(a,file,origins,next.candidate,firsthashes)
        push!(history,merge(r,(trial=count(r->r.k>0,history)+1,method=next.method,weight=next.weight,acquisition=next.acquisition,feasibility=next.feasibility)))
        atomic_save(historyfile;history);paper1_csv(joinpath(root,"history.csv"),history)
        println("RANDOM_ONLY BO $id $(last(history).trial)/12 K=$(r.k) m=$(r.multiplier) valid=$(r.valid)");flush(stdout)
    end
    selected=ResyncV4Metrics.select_scheme(history;floors,atol=a.spec["numerics"]["selection_absolute_tie_tolerance"],rtol=a.spec["numerics"]["selection_relative_tie_tolerance"])
    s=selected.selected;paper1_csv(joinpath(root,"observed_front.csv"),selected.front)
    scheme_toml(done,Dict("status"=>"selected","test_eligible"=>true,"k"=>s.k,"multiplier"=>s.multiplier,
        "w1"=>s.w1,"spread_loss"=>s.spread_loss,"score"=>selected.selected_score,"baseline_score"=>selected.baseline_score,
        "history_sha256"=>scheme_sha(joinpath(root,"history.csv")),"test_accessed"=>false,"method_version"=>RP["version"],"donor_rule"=>"random"))
end

function ro_smoke()
    using_tests=joinpath(@__DIR__,"../../tests/assignment_tests.jl");include(using_tests)
    a=ro_inputs("duffing";role="smoke");file,origins=ro_generate(a,"validation");origin=first(origins)
    baseline_hash=""
    for (label,k,replay,boundary,record_copy,forks) in [("none",0,"none",false,false,false),("full",90,"full",true,true,true),("repeat",90,"full",true,true,false)]
        ctx=ro_context(a,file,origin;bases=20,m=1)
        out=joinpath(RR,"smoke",label);r=pd_rollout(a,ctx,out;k,m=1,seed=first(RP["selection"]["assignment_seeds"]),donor="random",replay,boundary,record_copy,forks)
        r["status"]=="complete" || error("Numerically invalid smoke: $label")
        if label=="none";baseline_hash=r["first_own_sha256"]
        else;r["first_own_sha256"]==baseline_hash || error("Smoke initial pairing changed");end
        ctx=nothing;GC.gc()
    end
    for scope in ["own","effective"],file in ["base_windows.csv","distribution_windows.csv"]
        read(joinpath(RR,"smoke/full",scope*"_"*file))==read(joinpath(RR,"smoke/repeat",scope*"_"*file)) || error("Seeded repeat differs")
    end
    read(joinpath(RR,"smoke/full/assignments.csv"))==read(joinpath(RR,"smoke/repeat/assignments.csv")) || error("Assignment repeat differs")
    scheme_toml(joinpath(RR,"smoke_passed.toml"),Dict("passed"=>true,"paired_initialization"=>true,"fork11_exact_parent"=>true,"seed_repeat_exact"=>true))
end

function ro_case_test(id)
    sel=TOML.parsefile(joinpath(ro_dir(id),"selection.toml"));sel["test_eligible"]||return
    a=ro_inputs(id;role="test",k=sel["k"])
    # The 1,000-base Duffing integration is created only after selection freeze.
    file,origins=ro_generate(a,"test";bases=id=="duffing" ? 1000 : 200);origin=first(origins);k=sel["k"];m=sel["multiplier"]
    cal=joinpath(ro_dir(id),"dynamics_calibration")
    isfile(joinpath(cal,"complete.toml"))||dy_calibrate(a,cal)
    firsthash="";comparisons=NamedTuple[]
    for (label,count,mult,seed,forks) in vcat([("no_correction",0,m,0,false)],[("resync",k,m,s,false) for s in RP["test"]["assignment_seeds"]])
        ro_status("test";system=id,policy=label,assignment_seed=seed)
        ctx=ro_context(a,file,origin;bases=200,m=mult);out=joinpath(ro_dir(id),"test",label,"seed$seed")
        sink=ro_dynamics_sink(a,out)
        rec=pd_rollout(a,ctx,out;k=count,m=mult,donor="random",seed,replay=count==0 ? "none" : "full",boundary=count>0,record_copy=count>0,forks,diagnostic_sink=sink)
        s=ro_summary(out,rec)
        if isempty(firsthash);firsthash=s.firsthash
        elseif !isempty(s.firsthash);s.firsthash==firsthash||error("Unpaired test");end
        push!(comparisons,(policy=label,assignment_seed=seed,k=count,multiplier=mult,valid=s.valid,w1=s.w1,spread_loss=s.spread_loss))
        ctx=nothing;GC.gc()
    end
    paper1_csv(joinpath(ro_dir(id),"test_comparison.csv"),comparisons)
    scheme_toml(joinpath(ro_dir(id),"test_complete.toml"),Dict("status"=>"complete","selection_sha256"=>scheme_sha(joinpath(ro_dir(id),"selection.toml")),"method_version"=>RP["version"],"physical_sha256"=>scheme_sha(file)))
end

function ro_dynamics_sink(a,out)
    data=dy_data(a);recipe=dy_recipe(a,data);rows=NamedTuple[];flags=NamedTuple[]
    previous_own=nothing;previous_returned=nothing
    function sink(event,own,returned,bad)
        for (scope,A) in [("own",own),("returned",returned)]
            D,T,N=size(A);finite=[all(isfinite,view(A,:,:,j)) for j in 1:N]
            constants=[finite[j] && sqrt(mean(abs2,view(A,:,:,j).-mean(view(A,:,:,j);dims=2)))<=a.spec["numerics"]["constant_amplitude_tolerance"] for j in 1:N]
            prev=scope=="own" ? previous_own : previous_returned
            jump=prev===nothing || !all(finite) || !all(isfinite,prev) ? NaN : sqrt(mean(abs2,A[:,1,:].-prev))
            push!(flags,(event,scope,n_members=N,n_nonfinite=count(!,finite),n_constant=count(identity,constants),boundary_step_rms=jump))
            scope=="own" ? (previous_own=copy(A[:,end,:])) : (previous_returned=copy(A[:,end,:]))
            for item in [(lag=0,eligible=true);recipe.lags]
                lag=item.lag;value=NaN;npoints=0;status=all(finite) ? "unavailable_short_window" : "invalid_nonfinite_output"
                if all(finite)&&item.eligible
                    first=data.transient+a.spec["sync_len"]+2+(event-1)*T
                    f=sampled_features(A,lag,recipe.q;first_index=first,phase_step=data.phase)
                    try
                        ref=dy_reference(data,recipe,f,a.id,event,lag)
                        value=sliced_w1(f.X,ref,recipe.dirs[lag]);npoints=size(f.X,2)
                        status=isfinite(value) ? "computed" : "invalid_nonfinite_distance"
                    catch err
                        if err isa ArgumentError && occursin("forcing-phase",sprint(showerror,err))
                            status="unavailable_phase_match"
                        else
                            rethrow()
                        end
                    end
                end
                push!(rows,(event,stop_base=event*recipe.sel["multiplier"],scope,lag,value,status,n_members=N,n_points=npoints,segment_steps=T,
                    metric=lag==0 ? "joint_state_sliced_w1" : "ordered_lag_pair_sliced_w1",phase_matched=data.phase!=0))
            end
        end
        if event%5==0
            dy_csv(joinpath(out,"segment_dynamics.csv"),rows);dy_csv(joinpath(out,"dynamics_flags.csv"),flags)
        end
    end
    sink
end

function ro_controls(id;phase="mechanism")
    sel=TOML.parsefile(joinpath(ro_dir(id),"selection.toml"));sel["test_eligible"]||return
    k=sel["k"];m=sel["multiplier"];a=ro_inputs(id;role="control",k);file=joinpath(ro_dir(id),"test_physical.jld2");origin=a.spec["sync_len"]+1
    k==0 && (scheme_toml(joinpath(ro_dir(id),"controls_not_applicable.toml"),Dict("reason"=>"No correction selected; no positive K invented"));return)
    jobs=NamedTuple[];seed0=first(RP["test"]["assignment_seeds"])
    for r in 0:1,b in 0:1
        push!(jobs,(label="factorial/b$(b)_r$(r)",seed=seed0,replay=r==1 ? "full" : "none",boundary=b==1,copy=true,recipient="blind",L=0,forks=b==1&&r==1,bases=200))
    end
    for seed in RP["test"]["assignment_seeds"]
        push!(jobs,(label="recipient/random",seed,replay="full",boundary=true,copy=true,recipient="random",L=0,forks=false,bases=200))
        for source in ["recent","training"]
            push!(jobs,(label="history_source/"*source,seed,replay=source,boundary=true,copy=false,recipient="blind",L=a.spec["base_tau"],forks=false,bases=200))
        end
    end
    lengths=sort(unique([1;[max(1,round(Int,a.spec["base_tau"]*x)) for x in [1/64,1/32,1/16,1/8,3/16,1/4,3/8,1/2,3/4,1,1.5,2,3,4,6,8,12,16,24,32,48,64,96,128]]]))
    for L in lengths
        push!(jobs,(label="history_length/steps$L",seed=seed0,replay="recent",boundary=true,copy=true,recipient="blind",L,forks=false,bases=200))
    end
    if id=="duffing"
        for pol in ["none","full"]
            push!(jobs,(label="long/"*pol,seed=seed0,replay=pol=="none" ? "none" : "full",boundary=pol!="none",copy=pol!="none",recipient="blind",L=0,forks=false,bases=1000))
        end
    end
    for j in jobs
        category=startswith(j.label,"long/") ? "long" : startswith(j.label,"history_length/") ? "length" : "mechanism"
        category==phase || continue
        ro_status("controls";system=id,policy=j.label,assignment_seed=j.seed)
        count=j.label=="long/none" ? 0 : k
        ctx=ro_context(a,file,origin;bases=j.bases,m)
        pd_rollout(a,ctx,joinpath(ro_dir(id),j.label,"seed$(j.seed)");k=count,m,seed=j.seed,donor="random",recipient=j.recipient,replay=j.replay,L=j.L,boundary=j.boundary,record_copy=j.copy,forks=j.forks)
        ctx=nothing;GC.gc()
    end
end
function ro_replication(id,bankseed,physical)
    sel=TOML.parsefile(joinpath(ro_dir(id),"selection.toml"));sel["test_eligible"]||return
    a=ro_inputs(id;role="replication",k=sel["k"]);root=joinpath(ro_dir(id),"replication","bank$(bankseed)_physical$(physical)")
    isfile(joinpath(root,"complete.toml"))&&return
    mkpath(root);ro_status("replication_training";system=id,bank_seed=bankseed,physical_seed=physical)
    bank=joinpath(RR,"model_pools",id,"seed$bankseed");mkpath(bank)
    prefix=JLD2.load(joinpath(a.root,"training.jld2"),"traj")
    data=prepare_data(a.cfg,hcat(prefix,prefix[:,end]),1);cfg=esn_base_config(a.cfg)
    meta=_ckpt_meta_path(bank)
    if !isfile(meta);JLD2.jldsave(meta;fingerprint=_ckpt_fingerprint(cfg,bankseed));end
    Threads.@threads for j in 1:450
        path=_ckpt_member_path(bank,j);isfile(path)&&continue
        member=highdim_train(data.train_input,data.train_target,cfg,bankseed+j-1,a.spec["balanced_input"])
        _jldsave_quiet(path*".tmp";ps=member[1],st=member[2]);mv(path*".tmp",path;force=true)
    end
    origin=a.spec["sync_len"]+1;bases=200;base=a.spec["base_tau"];file=joinpath(root,"physical.jld2")
    if !isfile(file)
        n=origin+bases*base
        fresh=haskey(a.spec,"physics") ? highdim_fresh(a.cfg,n,physical,a.spec["physics"]) : scheme_fresh(a.cfg,n,physical,a.spec["physical_design"])
        all(isfinite,fresh)||error("Nonfinite replication physics")
        atomic_save(file;traj=hcat(prefix,fresh),physical_seed=physical)
    end
    for pol in ["none","full"]
        ro_status("replication";system=id,bank_seed=bankseed,physical_seed=physical,policy=pol)
        ctx=try
            ro_context(a,file,origin;bases,m=sel["multiplier"],bank,bankseed,cohortfile=joinpath(root,"cohort.toml"))
        catch err
            if err isa ErrorException && (occursin("refill exhausted",err.msg)||occursin("Initial refill failed",err.msg))
                scheme_toml(joinpath(root,"complete.toml"),Dict("status"=>"refill_failed","reason"=>err.msg,"reserve_cap"=>450));return
            end
            rethrow()
        end
        pd_rollout(a,ctx,joinpath(root,pol);k=pol=="none" ? 0 : sel["k"],m=sel["multiplier"],
            donor="random",seed=first(RP["test"]["assignment_seeds"]),replay=pol=="none" ? "none" : "full",boundary=pol!="none",record_copy=pol!="none")
        ctx=nothing;GC.gc()
    end
    scheme_toml(joinpath(root,"complete.toml"),Dict("status"=>"complete","bank_seed"=>bankseed,"physical_seed"=>physical,"crossed_design_not_iid"=>true))
end
include("cost_reference.jl")
function ro_main()
    mkpath(RR);RP["donor_rule_is_control_factor"]==false || error("Donor cannot be a comparison factor")
    ro_status("smoke")
    isfile(joinpath(RR,"smoke_passed.toml"))||ro_smoke()
    for id in RP["cases"]
        try
            ro_select(id)
        catch err
            if err isa ErrorException && (occursin("refill exhausted",err.msg)||occursin("Initial refill failed",err.msg))
                scheme_toml(joinpath(ro_dir(id),"selection.toml"),Dict("status"=>"refill_failed_no_selection","reason"=>err.msg,"test_eligible"=>false,"method_version"=>RP["version"]))
            else
                rethrow()
            end
        end
        GC.gc()
    end
    ro_freeze(joinpath(RR,"all_selections_frozen.toml"),Dict("method_version"=>RP["version"],"test_generated_before_freeze"=>false,
        "selection_sha256"=>Dict(id=>scheme_sha(joinpath(ro_dir(id),"selection.toml")) for id in RP["cases"])))
    for id in RP["cases"];ro_case_test(id);GC.gc();end
    ro_cost_references()
    for phase in ["mechanism","long","length"],id in RP["cases"];ro_controls(id;phase);GC.gc();end
    for (ci,id) in enumerate(RP["cases"]),bankseed in [310000,320000,330000],physical in [2026121501+100ci,2026121502+100ci]
        ro_replication(id,bankseed,physical);GC.gc()
    end
    ro_status("complete")
end
if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    ro_main()
end
