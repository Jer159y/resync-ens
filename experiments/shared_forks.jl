# Reuse only predictions of unselected members with identical states and inputs.
# All four branches, selected members, scores and parent checks remain present.
const FORK_AUDIT_SINK=Ref{Any}(nothing)
function control_forks_shared(ctx,s,endstates,cands,replayed,donorinputs,bad,base,mu,sd,target,numerics)
    N=ctx.n;D=length(ctx.x0);tau=ctx.τ;rows=NamedTuple[];expected=""
    carried=Any[deepcopy(v) for v in endstates];xin=[copy(v[:,end]) for v in cands]
    unchanged=Vector{Matrix{Float64}}(undef,N);newstates=Vector{Any}(undef,N);geom=fill(NaN,N,2)
    generate_candidates!(unchanged,newstates,geom,ctx,carried,xin,trues(N),false)
    for r in 0:1,b in 0:1
        out=copy(unchanged)
        if r!=0 || b!=0
            Threads.@threads for q in eachindex(bad)
                j=bad[q];ps,_,esn=ctx.ensemble[j]
                st=deepcopy(r==1 ? replayed[j] : endstates[j])
                input=copy(b==1 ? donorinputs[j] : cands[j][:,end])
                prediction,_=ReservoirComputing.predict(esn,tau,ps,st;initialdata=input)
                out[j]=Matrix{Float64}(prediction)
            end
        end
        A=cat(out...;dims=3);r==1 && b==1 && (expected=control_hash(A))
        FORK_AUDIT_SINK[]===nothing || FORK_AUDIT_SINK[](s,r,b,A)
        Z=(A.*reshape(ctx.norm.sd,D,1,1).+reshape(ctx.norm.mu,D,1,1).-reshape(mu,D,1,1))./reshape(sd,D,1,1)
        y=(ctx.truth[:,s*tau+1:(s+1)*tau].*ctx.norm.sd.+ctx.norm.mu.-mu)./sd
        valid=all(isfinite,Z);pm=ResyncV4Metrics.probability_metrics(Z,y;stride=max(1,base÷20))
        push!(rows,(event=s,boundary_input=b,history_replay=r,forecast_start_step=s*tau+1,forecast_stop_step=(s+1)*tau,
            window_base_intervals=tau÷base,n_members=N,n_recipients=length(bad),valid=valid,
            crps=pm.crps,spread=valid ? ResyncV4Metrics.window_spread(Z) : NaN,
            segment_marginal_w1=valid ? ResyncV4Metrics.marginal_w1(Z,target) : NaN,
            scope="conditional_next_own_segment_under_common_parent_history"))
    end
    rows,expected
end
