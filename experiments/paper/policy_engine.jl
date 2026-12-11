# Runs inside the isolated frozen runtime assembled by the supervisor.
include("common.jl")
include("physicad_core.jl")
include(joinpath(@__DIR__,"matched_controls.jl"))
include("shared_forks.jl")
const PD=TOML.parsefile(joinpath(@__DIR__,"../../configs/paper/protocol.toml"))
const PDROOT=abspath(get(ENV,"PHYSICAD_RESULTS",joinpath(@__DIR__,"../../results")))
function pd_context(a;bases=200,m=1,all_members=false,datafile=nothing,bank=a.bank,seed=1234,cohort=nothing,pool=450)
    base=a.spec["base_tau"];origin=a.spec["sync_len"]+1;file=datafile===nothing ? joinpath(a.root,"test.jld2") : datafile
    cfg=deepcopy(a.cfg);cfg["system"]["data_file"]=file
    dir=joinpath(PDROOT,"context",a.id,"seed$(seed)_m$(m)");mkpath(dir)
    ctx=build_resync_context(sys_from_config(cfg,file);n_ensemble=pool,τ=m*base,n_segments=bases÷m,
        checkpoint_dir=bank,seed_start=seed,log_dir=dir,log_name="context",test_offset=origin,sync_len=origin-1,need_geometry=false)
    all_members && return ctx
    ids=cohort===nothing ? TOML.parsefile(joinpath(a.root,"cohorts/test.toml"))["member_ids"] : cohort
    subset_context(ctx,ids)
end
function pd_flush(out,own,returned,events,forks,diagnostics,timing)
    control_save(own,out,"own");control_save(returned,out,"effective")
    for (name,rows) in [("assignments",events),("conditional_forks",forks),("member_diagnostics",diagnostics),("timing",timing)]
        isempty(rows)||paper1_csv(joinpath(out,name*".csv"),rows)
    end
end
function pd_rollout(a,ctx,out;k,m,recipient="blind",donor="random",seed=2026121401,
        replay="full",L=0,boundary=true,record_copy=true,forks=false,anchor=false,diagnostic_sink=nothing)
    donor=="random" || error("Only random donors are permitted in this method")
    done=joinpath(out,"complete.toml")
    if isfile(done)
        record=TOML.parsefile(done)
        if anchor
            record["status"]=="complete"||error("Original-policy smoke is invalid")
            check_anchor(a,out,k,m;prefix=ctx.predict_len÷a.spec["base_tau"]!=200)
        end
        return record
    end
    mkpath(out);N=ctx.n;D=length(ctx.x0);base=a.spec["base_tau"];tau=ctx.τ;bases=ctx.predict_len÷base
    num=a.spec["numerics"];kwargs=(probability_stride=max(1,base÷20),dimension_samples=num["effective_dimension_sample_times"],constant_tol=num["constant_amplitude_tolerance"])
    oe=WindowEvaluator(base,N,bases,a.target,a.reference["spread_reference"];kwargs...)
    re=WindowEvaluator(base,N,bases,a.target,a.reference["spread_reference"];kwargs...)
    states=Any[deepcopy(v) for v in ctx.init_states];xin=[copy(ctx.x0) for _ in 1:N]
    need_history=k>0 && replay in ["full","recent"]
    hist=need_history ? [Matrix{Float64}(undef,D,ctx.predict_len) for _ in 1:N] : Matrix{Float64}[]
    src=zeros(Int,N,ctx.n_segments);cands=Vector{Matrix{Float64}}(undef,N);ends=Vector{Any}(undef,N);geom=fill(NaN,N,2)
    events=NamedTuple[];forkrows=NamedTuple[];diags=NamedTuple[];timing=NamedTuple[];firsthash="";expected="";started=time()
    ref=(lo=reshape([quantile(view(a.target,d,:),.005) for d in 1:D],D,1),hi=reshape([quantile(view(a.target,d,:),.995) for d in 1:D],D,1))
    try
    for s in 1:ctx.n_segments
        tick=time();generate_candidates!(cands,ends,geom,ctx,states,xin,trues(N),false);A=cat(cands...;dims=3)
        s==1 && (firsthash=control_hash(Array(view(A,:,1:base,:))))
        !isempty(expected)&&control_hash(A)!=expected&&error("Aligned fork did not reproduce the next parent candidate")
        finite=[all(isfinite,v) for v in cands]
        scores=criterion_scores(:feature_distance_from_centroid,SegmentPool(cands,finite,geom,s,20260923),ctx)
        bad=pd_recipients(scores,finite,k,recipient;seed,event=s)
        donors=replay=="training" ? Dict{Int,Int}() : pd_donors(bad,finite,donor;seed,event=s)
        states=Any[deepcopy(v) for v in ends];xin=[copy(v[:,end]) for v in cands];B=copy(A)
        if need_history
            cols=seg_range(s,tau);for j in 1:N;hist[j][:,cols].=cands[j];src[j,s]=j;end
            before=copy(src[:,1:s])
            for j in bad
                d=donors[j];hist[j][:,cols].=cands[d];src[j,1:s-1].=view(before,d,1:s-1);src[j,s]=j
            end
            Threads.@threads for j in bad
                ps,_,esn=ctx.ensemble[j]
                if replay=="full" || L>=s*tau
                    Y=assemble_history(hist,src,j,s,tau)
                    states[j]=warmup_full_history(ps,ctx.init_states[j],esn,Y;x0=ctx.x0)
                else
                    inputs=Matrix{Float64}(undef,D,L)
                    for (q,t) in enumerate(s*tau-L:s*tau-1)
                        seg=cld(t,tau);inputs[:,q].=view(hist[src[j,seg]],:,t)
                    end
                    states[j]=TestUtils.warmup_teacher_forcing(ps,deepcopy(ctx.init_states[j]),esn,inputs)
                end
            end
        end
        for j in bad
            start=0;d=get(donors,j,0)
            if replay=="training"
                start,Y=pd_training_window(ctx.train_target,L,seed,s,j);ps,_,esn=ctx.ensemble[j]
                states[j]=TestUtils.warmup_teacher_forcing(ps,deepcopy(ctx.init_states[j]),esn,view(Y,:,1:L))
                boundary && (xin[j]=copy(Y[:,end]))
            else
                record_copy && (B[:,:,j].=cands[d]);boundary && (xin[j]=copy(cands[d][:,end]))
            end
            push!(events,(event=s,slot=j,model_id=ctx.member_ids[j],donor_slot=d,donor_model_id=d==0 ? 0 : ctx.member_ids[d],training_start=start,
                recipient_rule=recipient,donor_rule=replay=="training" ? "training_window" : donor,assignment_seed=seed,history_rule=replay,history_steps=L))
        end
        seconds=time()-tick;push!(timing,(event=s,stop_base=s*m,rollout_seconds=seconds,cumulative_rollout_seconds=sum((x.rollout_seconds for x in timing);init=0.)+seconds))
        AZ=(A.*reshape(ctx.norm.sd,D,1,1).+reshape(ctx.norm.mu,D,1,1).-reshape(a.mu,D,1,1))./reshape(a.sd,D,1,1)
        BZ=(B.*reshape(ctx.norm.sd,D,1,1).+reshape(ctx.norm.mu,D,1,1).-reshape(a.mu,D,1,1))./reshape(a.sd,D,1,1)
        # Optional diagnostics consume current segments only; no RNG/state/history mutation.
        diagnostic_sink===nothing || diagnostic_sink(s,AZ,BZ,bad)
        y=(ctx.truth[:,(s-1)*tau+1:s*tau].*ctx.norm.sd.+ctx.norm.mu.-a.mu)./a.sd
        for (scope,Z,e) in [("own",AZ,oe),("returned",BZ,re)]
            for lo in 1:base:tau
                ii=lo:lo+base-1;push_base!(e,view(Z,:,ii,:),view(y,:,ii))
            end
        end
        flags=pd_member_diagnostics(AZ,ref,num["constant_amplitude_tolerance"]);bset=Set(bad)
        # Also record blind top-K propensity under no correction, never call this physical failure.
        blind=pd_recipients(scores,finite,min(get(a.spec,"diagnostic_k",k),N-1),"blind";seed,event=s);top=Set(blind)
        for j in 1:N
            f=flags[j];push!(diags,(event=s,stop_base=s*m,slot=j,model_id=ctx.member_ids[j],selected=j in bset,blind_top_k=j in top,
                score=scores[j],finite=f.finite,constant=f.constant,coordinate_envelope_exceedance=f.coordinate_envelope_exceedance))
        end
        if forks && s<ctx.n_segments
            replay=="full" && boundary || error("Fork parent must use full aligned peer correction")
            forkfn=get(ENV,"RESYNC_SHARED_FORKS","1")=="1" ? control_forks_shared : control_forks
            rows,expected=forkfn(ctx,s,ends,cands,states,xin,bad,base,a.mu,a.sd,a.target,num);append!(forkrows,rows)
        end
        if s%5==0 || s==ctx.n_segments
            pd_flush(out,oe,re,events,forkrows,diags,timing)
            scheme_toml(joinpath(out,"progress.toml"),Dict("case"=>a.id,"event"=>s,"events"=>ctx.n_segments,"base_windows"=>s*m))
            println("PHYSICAD $(a.id) $(basename(out)) event=$s/$(ctx.n_segments)");flush(stdout)
        end
    end
    catch err
        if err isa V4NumericalForecastError
            pd_flush(out,oe,re,events,forkrows,diags,timing)
            scheme_toml(done,Dict("status"=>"invalid_forecast","reason"=>err.reason,"case"=>a.id));return TOML.parsefile(done)
        end
        rethrow()
    end
    pd_flush(out,oe,re,events,forkrows,diags,timing)
    paper1_csv(joinpath(out,"own_summary.csv"),[finish(oe)]);paper1_csv(joinpath(out,"returned_summary.csv"),[finish(re)])
    status=finish(re).valid ? "complete" : "invalid_forecast"
    scheme_toml(done,Dict("status"=>status,"case"=>a.id,"k"=>k,"multiplier"=>m,"base_intervals"=>bases,
        "first_own_sha256"=>firsthash,"evaluation_role"=>get(a.spec,"evaluation_role","unspecified"),"method_version"=>PD["version"],"assignment_seed"=>seed,"recipient_rule"=>recipient,"donor_rule"=>donor,
        "execution_threads"=>Threads.nthreads(),"blas_threads"=>BLAS.get_num_threads(),"execution_source_manifest_sha256"=>scheme_sha(joinpath(@__DIR__,"../../configs/source_hashes.json")),"shared_forks"=>get(ENV,"RESYNC_SHARED_FORKS","1")=="1","history_rule"=>replay,"own_valid"=>finish(oe).valid,"raw_saved"=>false,"seconds"=>time()-started,"n_conditional_events"=>forks ? ctx.n_segments-1 : 0))
    if anchor
        status=="complete"||error("Original-policy smoke is invalid")
        check_anchor(a,out,k,m;prefix=bases!=200)
    end
    TOML.parsefile(done)
end
