# Portable entry point for the current random-donor paper; no historical experiment is launched.
include("run_random_only.jl")
const PUBLIC_EVIDENCE=normpath(joinpath(@__DIR__,"../../data/evidence/evidence"))
function prepare_published(id;validation=false)
    mkpath(ro_dir(id))
    for f in ["selection.toml","scales.toml","history.csv","observed_front.csv"]
        src=joinpath(PUBLIC_EVIDENCE,"cases",id,f);dst=joinpath(ro_dir(id),f)
        if isfile(src)
            !isfile(dst) && cp(src,dst)
            scheme_sha(dst)==scheme_sha(src)||error("Use a fresh PHYSICAD_RESULTS directory for the published selected policy")
        end
    end
    freeze=joinpath(PDROOT,"all_selections_frozen.toml")
    !isfile(freeze) && cp(joinpath(PUBLIC_EVIDENCE,"provenance/all_selections_frozen.toml"),freeze)
    cohorts=joinpath(PUBLIC_EVIDENCE,"cases",id,"cohorts")
    mkpath(joinpath(ro_dir(id),"cohorts"))
    for f in readdir(cohorts)
        dst=joinpath(ro_dir(id),"cohorts",f);!isfile(dst)&&cp(joinpath(cohorts,f),dst)
    end
    for role in ["validation","test"]
        src=joinpath(INPUT_ROOT,"physical",id,role*"_physical.jld2");dst=joinpath(ro_dir(id),role*"_physical.jld2")
        !isfile(dst)&&cp(src,dst)
    end
end
function check_published(id,out,policy,seed;bases=200)
    original=joinpath(PUBLIC_EVIDENCE,"cases",id,"test",policy,"seed$seed")
    got=TOML.parsefile(joinpath(out,"complete.toml"));expected=TOML.parsefile(joinpath(original,"complete.toml"))
    got["first_own_sha256"]==expected["first_own_sha256"]||error("First own output differs from the frozen paper")
    for scope in ["own","effective"],stem in ["base_windows","distribution_windows"]
        n=scope*"_"*stem*".csv";x=control_csv(joinpath(original,n));y=control_csv(joinpath(out,n))
        @assert length(y)==(stem=="base_windows" ? bases : bases÷10)
        # CSV numeric scores, rather than machine-dependent timestamps or file metadata.
        keys=stem=="base_windows" ? [:spread,:spread_loss,:crps] : [:w1]
        for key in keys,(a,b) in zip(x,y)
            @assert isapprox(control_num(a[key]),control_num(b[key]);atol=1e-9,rtol=1e-9)
        end
    end
    scheme_toml(joinpath(out,"reproduction_check.toml"),Dict("status"=>"passed","base_intervals"=>bases,"first_own_hash_exact"=>true,"score_tolerance"=>1e-9))
end
function prefix(id;bases=20,allseeds=false,dynamics=false)
    prepare_published(id);a=ro_inputs(id;role="reproduction");sel=TOML.parsefile(joinpath(ro_dir(id),"selection.toml"));m=sel["multiplier"]
    jobs=[("no_correction",0,0);[("resync",sel["k"],s) for s in (allseeds ? RP["test"]["assignment_seeds"] : RP["test"]["assignment_seeds"][1:1])]]
    for (policy,k,seed) in jobs
        ctx=ro_context(a,joinpath(ro_dir(id),"test_physical.jld2"),a.spec["sync_len"]+1;bases,m)
        out=joinpath(ro_dir(id),bases==200 ? (dynamics ? "test_with_dynamics" : "test") : "prefix$(bases)",policy,"seed$seed")
        sink=dynamics ? ro_dynamics_sink(a,out) : nothing
        pd_rollout(a,ctx,out;k,m,seed,donor="random",replay=k==0 ? "none" : "full",boundary=k>0,record_copy=k>0,diagnostic_sink=sink)
        check_published(id,out,policy,seed;bases)
        println("PAPER_ANCHOR_OK ",id," ",policy," seed=",seed," bases=",bases);flush(stdout)
        ctx=nothing;GC.gc()
    end
end
length(ARGS)>=2||error("Usage: reproduce.jl <case> prefix|test|dynamics|controls|history|long|replication|bo|train|calibration")
id,stage=ARGS[1:2];id in RP["cases"]||error("Case not in current paper")
if stage=="bo"
    # Selection must be a new validation-only run; never preload the published selection.
    isfile(joinpath(ro_dir(id),"selection.toml"))&&error("Use a new PHYSICAD_RESULTS directory for independent BO")
    ro_select(id)
elseif stage=="prefix"
    prefix(id)
elseif stage in ["test","dynamics"]
    prefix(id;bases=200,allseeds=true,dynamics=stage=="dynamics")
elseif stage in ["controls","history","long"]
    prepare_published(id);ro_controls(id;phase=stage=="controls" ? "mechanism" : stage=="history" ? "length" : "long")
elseif stage=="replication"
    prepare_published(id)
    ci=findfirst(==(id),RP["cases"])
    for bank in [310000,320000,330000],physical in [2026121501+100ci,2026121502+100ci];ro_replication(id,bank,physical);end
elseif stage=="dimension_reference"
    prepare_published(id);include("dimension_reference.jl")
elseif stage=="dynamics_reference"
    prepare_published(id);dy_calibrate(case_inputs(id),joinpath(ro_dir(id),"dynamics_calibration"))
elseif stage=="climatology"
    prepare_published(id);include("climatology.jl")
elseif stage=="snapshots"
    prepare_published(id);include("snapshots.jl")
elseif stage=="calibration"
    include("data_and_calibration.jl")
elseif stage=="train"
    a=case_inputs(id);X=JLD2.load(joinpath(a.root,"training.jld2"),"traj");d=prepare_data(a.cfg,hcat(X,X[:,end]),1);cfg=esn_base_config(a.cfg)
    bank=joinpath(RUN_ROOT,id,"retrained_models");mkpath(bank);JLD2.jldsave(_ckpt_meta_path(bank);fingerprint=_ckpt_fingerprint(cfg,1234))
    Threads.@threads for j in 1:450
        path=_ckpt_member_path(bank,j);isfile(path)&&continue
        member=highdim_train(d.train_input,d.train_target,cfg,1234+j-1,a.spec["balanced_input"]);_jldsave_quiet(path;ps=member[1],st=member[2])
    end
else
    error("Unsupported stage: $stage")
end
