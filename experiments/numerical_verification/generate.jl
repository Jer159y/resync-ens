# Physical-data sensitivity only: never loads, trains or changes a surrogate model.
include("../paper/common.jl")
const NR_ORIGINAL=abspath(get(ENV,"NUMERICAL_REFINEMENT_PHYSICAL_ROOT",joinpath(INPUT_ROOT,"physical")))
const NR_OUT=abspath(get(ENV,"NUMERICAL_REFINEMENT_RESULTS",joinpath(@__DIR__,"../../results/numerical_verification")))
function nr_initial(a,offset)
    p=joinpath(NR_ORIGINAL,a.id,"test_physical.jld2")
    q=JLD2.load(p,"traj");col=a.spec["training_prefix_length"]+offset
    x=copy(q[:,col]);q=nothing
    x,p,col
end
function nr_embed(x,M)
    N=length(x);v=rfft(x);out=fill(real(v[1])/N,M)
    for j in 1:M,k in 1:N÷2-1
        out[j]+=2real(v[k+1]*cis(2pi*k*(j-1)/M))/N
    end
    for j in 1:M;out[j]+=real(v[end])*cos(pi*N*(j-1)/M)/N;end
    out
end
function nr_nl(v,c,dealias)
    !dealias && return ks_nl(v,c)
    N=c.N;M=3N÷2;w=zeros(ComplexF64,M÷2+1)
    w[1:N÷2].=v[1:N÷2].*(M/N);w[N÷2+1]=v[end]*(M/N)/2
    z=rfft(irfft(w,M).^2)
    c.g.*z[1:N÷2+1].*(N/M)
end
function nr_ksstep(v,c,dealias)
    Nv=nr_nl(v,c,dealias);a=c.E2.*v.+c.Q.*Nv;Na=nr_nl(a,c,dealias)
    b=c.E2.*v.+c.Q.*Na;Nb=nr_nl(b,c,dealias)
    d=c.E2.*a.+c.Q.*(2Nb.-Nv);Nc=nr_nl(d,c,dealias)
    c.E.*v.+Nv.*c.f1.+2 .* (Na.+Nb).*c.f2.+Nc.*c.f3
end
function nr_trajectory(a,x0,t0,h,n;grid=length(x0),dealias=false)
    p=a.cfg["system"];physical=get(a.spec,"physics",Dict());dt=get(physical,"dt",p["dt"])
    sub=round(Int,dt/h);isapprox(sub*h,dt;atol=1e-12)||error("Invalid save/integration interval")
    x=grid==length(x0) ? copy(x0) : nr_embed(x0,grid);A=Matrix{Float64}(undef,length(x0),n)
    bufs=[zeros(length(x)) for _ in 1:5]
    c=a.id=="cdv" ? cdv_coeffs(p) : nothing
    qg=a.id=="rp20" ? LowOrderQG.load_model(physical["reference_dir"]) : nothing
    w=a.id=="thomas16" ? qhd_workspace(length(x)) : nothing
    kc=a.id=="ks200" ? ks_etdrk4_setup(grid,p["L"],p["nu"],h;damp=get(p,"damp",0.)) : nothing
    v=a.id=="ks200" ? rfft(x) : ComplexF64[]
    f(u,t)=[u[2],-p["delta"]*u[2]+p["alpha"]*u[1]-p["beta"]*u[1]^3+p["gamma"]*cos(p["omega"]*t)]
    for j in 1:n
        for k in 1:sub
            if a.id=="duffing"
                t=t0+((j-1)*sub+k-1)*h
                b1=f(x,t);b2=f(x.+h/2 .*b1,t+h/2);b3=f(x.+h/2 .*b2,t+h/2);b4=f(x.+h.*b3,t+h)
                x .+= h/6 .* (b1.+2b2.+2b3.+b4)
            elseif a.id=="cdv";cdv_rk4!(x,h,c,bufs...)
            elseif a.id=="rp20";LowOrderQG.rk4!(x,h,qg,bufs...)
            elseif a.id=="thomas16";qhd_step!(x,h,"thomas16",physical["parameter"],w)
            elseif a.id=="ks200";v=nr_ksstep(v,kc,dealias)
            else;error("Unknown case");end
        end
        if a.id=="ks200";A[:,j].=irfft(v,grid)[1:grid÷length(x0):end]
        else;A[:,j].=x;end
    end
    all(isfinite,A)||error("Nonfinite physical refinement: $(a.id), h=$h, grid=$grid")
    A
end
function nr_stats(A,sd,lag)
    Z=A./sd;D=size(A,1)
    (means=vec(mean(Z;dims=2)),variances=vec(var(Z;dims=2,corrected=false)),
     lag_covariance=[mean((Z[d,1:end-lag].-mean(Z[d,:])).*(Z[d,lag+1:end].-mean(Z[d,:]))) for d in 1:D])
end
function nr_main(id)
    a=case_inputs(id);out=joinpath(NR_OUT,id);mkpath(out);isfile(joinpath(out,"complete.toml"))&&return
    base=a.spec["base_tau"];physics=get(a.spec,"physics",Dict());p=a.cfg["system"]
    dt=get(physics,"dt",p["dt"]);h=get(physics,"internal_dt",p["int_dt"])
    offset=a.spec["sync_len"]+1;x0,file,col=nr_initial(a,offset)
    t0=id=="duffing" ? (a.spec["physical_design"]["duffing_transient"]+offset)*dt : 0.
    N=length(x0);levels=[("h",h,N,false),("h2",h/2,N,false),("h4",h/4,N,false)]
    id=="ks200" && append!(levels,[("N128",h/4,128,false),("N256",h/4,256,false),("dealiased64",h/4,64,true)])
    runs=Dict{String,Matrix{Float64}}();times=NamedTuple[];n=200base
    for (label,step,grid,dealias) in levels
        started=time();A=nr_trajectory(a,x0,t0,step,n;grid,dealias);runs[label]=A
        atomic_save(joinpath(out,label*".jld2");traj=A,initial_state=x0,initial_time=t0,step,grid,dealias)
        push!(times,(condition=label,step,grid,dealias,seconds=time()-started))
        paper1_csv(joinpath(out,"timing.csv"),times)
        println("REFINEMENT $id $label complete");flush(stdout)
    end
    short=NamedTuple[];blocks=NamedTuple[];moments=NamedTuple[];finest=runs["h4"];lag=max(1,round(Int,.1base));shortn=max(1,round(Int,base/8))
    # Three fixed physical checkpoints. Short integrations share an identical state and forcing phase.
    for (checkpoint,off) in enumerate([offset,offset+20base,offset+40base])
        xx,_,_=nr_initial(a,off);tt=id=="duffing" ? (a.spec["physical_design"]["duffing_transient"]+off)*dt : 0.
        B=[nr_trajectory(a,xx,tt,h/factor,shortn) for factor in [1,2,4]]
        for j in 1:shortn
            push!(short,(checkpoint,lead_steps=j,physical_lead=j*dt,
                rms_h_h2=sqrt(mean(abs2,(B[1][:,j].-B[2][:,j])./a.sd)),
                rms_h2_h4=sqrt(mean(abs2,(B[2][:,j].-B[3][:,j])./a.sd))))
        end
    end
    for (label,A) in runs
        q=nr_stats(A,a.sd,lag);ref=nr_stats(finest,a.sd,lag)
        for d in 1:N
            push!(moments,(condition=label,coordinate=d,normalized_mean=q.means[d],normalized_variance=q.variances[d],lag_covariance=q.lag_covariance[d],
                mean_difference_from_h4=q.means[d]-ref.means[d],variance_difference_from_h4=q.variances[d]-ref.variances[d],lag_covariance_difference_from_h4=q.lag_covariance[d]-ref.lag_covariance[d]))
        end
        for b in 1:20
            idx=(b-1)*10base+1:b*10base;Z=A[:,idx]./a.sd;F=finest[:,idx]./a.sd
            push!(blocks,(condition=label,block=b,marginal_w1_vs_h4=ResyncV4Metrics.marginal_w1(reshape(Z,N,size(Z,2),1),F)))
        end
    end
    variability=NamedTuple[]
    for b in 1:19
        X=finest[:,(b-1)*10base+1:b*10base]./a.sd;Y=finest[:,b*10base+1:(b+1)*10base]./a.sd
        push!(variability,(block_a=b,block_b=b+1,marginal_w1=ResyncV4Metrics.marginal_w1(reshape(X,N,size(X,2),1),Y)))
    end
    for (name,rows) in [("short_time",short),("block_distances",blocks),("coordinate_statistics",moments),("within_h4_block_variation",variability)]
        paper1_csv(joinpath(out,name*".csv"),rows)
    end
    scheme_toml(joinpath(out,"complete.toml"),Dict("status"=>"complete","case"=>id,"base_intervals"=>200,"initial_saved_column"=>col,"physical_file_sha256"=>scheme_sha(file),"source_sha256"=>scheme_sha(@__FILE__),"new_training"=>false,"short_checkpoints"=>3,"short_horizon_steps"=>shortn,"phase_matched_Duffing"=>true,"statistical_equivalence_proven"=>false,"training_scales_frozen"=>true,"finest_time_step_not_exact_truth"=>true))
end
nr_main(ARGS[1])
