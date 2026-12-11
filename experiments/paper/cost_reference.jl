# Remeasure only missing six-thread untouched baselines; not new statistical replicates.
function ro_cost_references()
    for id in RP["cases"]
        sel=TOML.parsefile(joinpath(ro_dir(id),"selection.toml"));sel["test_eligible"]||continue
        original=joinpath(ro_dir(id),"test/no_correction/seed0")
        rec=TOML.parsefile(joinpath(original,"complete.toml"))
        get(rec,"execution_threads",2)==Threads.nthreads() && continue
        a=ro_inputs(id;role="matched_resource_cost_reference",k=sel["k"])
        file=joinpath(ro_dir(id),"test_physical.jld2");origin=a.spec["sync_len"]+1
        out=joinpath(ro_dir(id),"cost_reference","no_correction_threads$(Threads.nthreads())")
        ro_status("cost_reference";system=id,execution_threads=Threads.nthreads())
        ctx=ro_context(a,file,origin;bases=200,m=sel["multiplier"])
        pd_rollout(a,ctx,out;k=0,m=sel["multiplier"],donor="random",seed=0,replay="none",boundary=false,record_copy=false)
        for scope in ["own","effective"],stem in ["base_windows","distribution_windows"]
            f=scope*"_"*stem*".csv"
            read(joinpath(out,f))==read(joinpath(original,f)) || error("Resource-only baseline rerun changed scientific results")
        end
        scheme_toml(joinpath(out,"resource_equivalence.toml"),Dict("exact_scalar_output_match"=>true,"not_an_independent_replicate"=>true,
            "original_directory"=>original,"original_threads"=>get(rec,"execution_threads",2),"new_threads"=>Threads.nthreads()))
        ctx=nothing;GC.gc()
    end
end
