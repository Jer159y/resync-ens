using CairoMakie,DelimitedFiles,Statistics,TOML,SHA,Printf
root,out=abspath.(ARGS[1:2]);mkpath(out)
const cases=["duffing","cdv","ks200","rp20","thomas16"]
const names=["Duffing","CDV","KS","QG","Thomas"]
const seeds=[2026121401,2026121402,2026121403]
const rust="#B36145";const teal="#237E91";const gray="#727C83";const purple="#8E6B9E";const gold="#D39B3F"
const hashes=Dict{String,String}();const cache=Dict{String,Any}();const written=String[];const checks=Dict{String,Any}()
n(x)=x isa Number ? Float64(x) : parse(Float64,string(x))
function rows(path)
 path=abspath(path)
 get!(cache,path) do
  hashes[relpath(path,root)]=bytes2hex(open(sha256,path))
  a,h=readdlm(path,',',Any,'\n';header=true)
  [Dict(string(h[1,j])=>a[i,j] for j in axes(a,2)) for i in axes(a,1)]
 end
end
select(rs;kw...)=filter(r->all(string(r[string(k)])==string(v) for (k,v) in kw),rs)
function panel(;time=true,wide=false)
 f=Figure(size=(470,time ? 190 : 340),fontsize=22,figure_padding=(4,42,7,22))
 a=Axis(f[1,1];xlabel=time ? "" : "",xticklabelsize=21,yticklabelsize=21,xgridvisible=false,ygridcolor=(:gray,.12),yticks=WilkinsonTicks(3),ytickformat=vs->[@sprintf("%.3g",v) for v in vs])
 hidespines!(a,:t,:r);f,a
end
function savepanel(f,stem)
 save(joinpath(out,stem*".pdf"),f);push!(written,stem*".pdf")
end
function timeaxes!(a,c,upper;zero=true,lower=0.)
 xlims!(a,0,200);a.xticks=[0,100,200];c=="thomas16" && (a.xlabel="Base interval")
 ylims!(a,lower,upper>lower ? 1.06upper : lower+1.)
end
function percentaxes!(a,metric,low,high;xlabel="Whole-run change (%)")
 a.xlabel=metric=="spread_loss" ? "Spread-loss change (%)" : xlabel;a.ytickformat=Makie.automatic;a.yticks=(1:5,metric=="w1" ? names : fill("",5))
 ylims!(a,.5,5.5);a.yreversed=true
 pad=max(.07*(high-low),.15);xlims!(a,low-pad,high+pad)
 a.xticks=sort(unique(vcat([round(low;sigdigits=2),0.],high>.12*(high-low) ? [round(high;sigdigits=2)] : Float64[])))
end
function scorestream(c,subpath,metric)
 file=metric=="w1" ? "effective_distribution_windows.csv" : "effective_base_windows.csv"
 rr=rows(joinpath(root,"evidence/cases",c,subpath,file));key=metric=="w1" ? "stop_base" : "base_index"
 (n.([r[key] for r in rr]),n.([r[metric] for r in rr]))
end
runs=rows(joinpath(root,"run_summaries.csv"));summaryrep=rows(joinpath(root,"tables/replication_summary.csv"));pairsrep=rows(joinpath(root,"tables/replication_pairs.csv"))
# D: returned-population recipient/source controls, time curves plus paired whole-run effects.
for kind in ["recipient","source"],metric in ["w1","spread_loss","crps"]
 effects=Dict{String,Vector{Float64}}()
 for c in cases
  f,a=panel();upper=0.;means=Dict{String,Vector{Float64}}()
  for policy in ["reference","alternative"]
   trajectories=Vector{Vector{Float64}}();x=Float64[];wh=Float64[]
   color=kind=="recipient" ? (policy=="reference" ? rust : teal) : (policy=="reference" ? teal : gold)
   for seed in seeds
    path=kind=="recipient" ? (policy=="reference" ? "recipient/random/seed$seed" : "test/resync/seed$seed") : (policy=="reference" ? "history_source/recent/seed$seed" : "history_source/training/seed$seed")
    x,y=scorestream(c,path,metric=="spread_loss" ? "spread" : metric);@assert all(isfinite,y);push!(trajectories,y);push!(wh,metric=="spread_loss" ? mean(last(scorestream(c,path,"spread_loss"))) : mean(y));upper=max(upper,maximum(y))
    lines!(a,x,y;color=(color,.16),linewidth=1.)
   end
   Y=hcat(trajectories...);lines!(a,x,vec(mean(Y;dims=2));color=(color,.75),linewidth=2.3);means[policy]=wh
  end
  effects[c]=100 .* (means["alternative"]./means["reference"].-1)
  # Check every whole-run value against the original seed-level summary.
  for (j,seed) in enumerate(seeds)
   oldpath=kind=="recipient" ? "recipient/random/seed$seed" : "history_source/recent/seed$seed"
   newpath=kind=="recipient" ? "test/resync/seed$seed" : "history_source/training/seed$seed"
   oldstage=kind=="recipient" ? "recipient" : "history_source";newstage=kind=="recipient" ? "test" : "history_source"
   rr=only(select(runs;system=c,scope="returned",stage=oldstage,path=oldpath));nn=only(select(runs;system=c,scope="returned",stage=newstage,path=newpath))
   @assert isapprox(effects[c][j],100*(n(nn[metric])/n(rr[metric])-1);atol=1e-9,rtol=1e-10)
  end
  if metric=="spread_loss"
   refpath=joinpath(root,"evidence/inputs",c,"reference.toml");hashes[relpath(refpath,root)]=bytes2hex(open(sha256,refpath));sref=TOML.parsefile(refpath)["spread_reference"];hlines!(a,[sref];color="#39434B",linestyle=:dash,linewidth=2.3);upper=max(upper,sref)
  end
  timeaxes!(a,c,upper);savepanel(f,"$(kind)_$(c)_$(metric)_time")
 end
 f,a=panel(time=false);low=0.;high=0.;vlines!(a,[0.];color=gray,linestyle=:dash)
 for (j,c) in enumerate(cases)
  v=effects[c];low=min(low,minimum(v));high=max(high,maximum(v));color=kind=="recipient" ? teal : gold
  scatter!(a,v,j.+[-.09,0.,.09];color,markersize=9)
  scatter!(a,[mean(v)],[j-.17];color="#28333D",marker=:diamond,markersize=11)
 end
 percentaxes!(a,metric,low,high);savepanel(f,"$(kind)_$(metric)_whole")
end
checks["recipient_source_paired_effects_match_original"]=true
# E: all six crossed conditions, with original condition-level effects/uncertainty preserved.
for metric in ["w1","spread_loss","crps"]
 for c in cases
  f,a=panel();upper=0.;cells=sort(readdir(joinpath(root,"evidence/cases",c,"replication")))
  cells=filter(x->startswith(x,"bank"),cells);@assert length(cells)==6
  for (policy,color) in [("none",rust),("full",teal)]
   series=Vector{Vector{Float64}}();x=Float64[]
   for cell in cells
    x,y=scorestream(c,"replication/$(cell)/$(policy)",metric=="spread_loss" ? "spread" : metric);@assert all(isfinite,y);push!(series,y);upper=max(upper,maximum(y));lines!(a,x,y;color=(color,.12),linewidth=.9)
   end
   lines!(a,x,vec(mean(hcat(series...);dims=2));color=(color,.75),linewidth=2.3)
  end
  if metric=="spread_loss"
   refpath=joinpath(root,"evidence/inputs",c,"reference.toml");hashes[relpath(refpath,root)]=bytes2hex(open(sha256,refpath));sref=TOML.parsefile(refpath)["spread_reference"];hlines!(a,[sref];color="#39434B",linestyle=:dash,linewidth=2.3);upper=max(upper,sref)
  end
  timeaxes!(a,c,upper);savepanel(f,"replication_$(c)_$(metric)_time")
 end
 f,a=panel(time=false);low=0.;high=0.;vlines!(a,[0.];color=gray,linestyle=:dash)
 for (j,c) in enumerate(cases)
  rr=select(pairsrep;system=c,scope="returned",metric);@assert length(rr)==6
  banks=sort(unique(Int(n(r["bank_seed"])) for r in rr));starts=sort(unique(Int(n(r["physical_seed"])) for r in rr))
  for r in rr
   bi=findfirst(==(Int(n(r["bank_seed"]))),banks);pi=findfirst(==(Int(n(r["physical_seed"]))),starts)
   v=n(r["relative_change_pct"]);y=j+(bi-2)*.15+(pi-1.5)*.07
   scatter!(a,[v],[y];color=pi==1 ? teal : gold,marker=[:circle,:rect,:utriangle][bi],markersize=8);low=min(low,v);high=max(high,v)
  end
  r=only(select(summaryrep;system=c,scope="returned",metric));lo=n(r["relative_pct_bootstrap_low"]);hi=n(r["relative_pct_bootstrap_high"])
  lines!(a,[lo,hi],[j,j];color=:black,linewidth=2);scatter!(a,[n(r["relative_pct_mean"])],[j];color=:black,marker=:diamond,markersize=9)
  low=min(low,lo);high=max(high,hi)
 end
 percentaxes!(a,metric,low,high);savepanel(f,"replication_$(metric)_whole")
end
# B: all four original joint/lag diagnostics, without introducing extra temporal measures.
dyn=rows(joinpath(root,"tables/dynamics.csv"))
for lagindex in 1:4
 changes=Dict{String,Dict{String,Vector{Float64}}}()
 for c in cases
  base=joinpath(root,"evidence/cases",c,"test")
  nr=rows(joinpath(base,"no_correction/seed0/segment_dynamics.csv"));lags=sort(unique(Int(n(r["lag"])) for r in nr));@assert length(lags)==4;lag=lags[lagindex]
  f,a=panel();a.xticklabelsize=27;a.yticklabelsize=27;a.xlabelsize=26;upper=0.;ownbaseline=filter(r->r["scope"]=="own" && n(r["lag"])==lag,nr);@assert all(r->r["status"]=="computed",ownbaseline)
  x=n.([r["stop_base"] for r in ownbaseline]);y=n.([r["value"] for r in ownbaseline]);baseline=mean(y);upper=max(upper,maximum(y));lines!(a,x,y;color=(gray,.75),linewidth=2.)
  changes[c]=Dict{String,Vector{Float64}}()
  for (scope,color) in [("own",rust),("returned",teal)]
   series=Vector{Vector{Float64}}();whole=Float64[]
   for seed in seeds
    rr=filter(r->r["scope"]==scope && n(r["lag"])==lag,rows(joinpath(base,"resync/seed$seed/segment_dynamics.csv")))
    @assert all(r->r["status"]=="computed",rr);xx=n.([r["stop_base"] for r in rr]);yy=n.([r["value"] for r in rr]);@assert xx==x
    push!(series,yy);push!(whole,mean(yy));upper=max(upper,maximum(yy));lines!(a,xx,yy;color=(color,.15),linewidth=.9)
    old=only(select(dyn;system=c,policy="resync",seed="seed$seed",scope,lag_steps=lag));@assert isapprox(mean(yy),n(old["mean"]);atol=1e-10)
   end
   lines!(a,x,vec(mean(hcat(series...);dims=2));color=(color,.75),linewidth=2.2);changes[c][scope]=100 .* (whole./baseline.-1)
  end
  ref=only(select(dyn;system=c,policy="no_correction",seed="seed0",scope="own",lag_steps=lag))
  hlines!(a,[n(ref["reference_median"])];color=:black,linestyle=:dot,linewidth=1.)
  timeaxes!(a,c,upper);savepanel(f,"dynamics_$(c)_lag$(lagindex)_time")
 end
 f,a=panel(time=false);low=0.;high=0.;vlines!(a,[0.];color=gray,linestyle=:dash)
 for (j,c) in enumerate(cases),(scope,color,offset) in [("own",rust,-.11),("returned",teal,.11)]
  v=changes[c][scope];low=min(low,minimum(v));high=max(high,maximum(v));lines!(a,[minimum(v),maximum(v)],[j+offset,j+offset];color,linewidth=2.4);scatter!(a,[mean(v)],[j+offset];color,marker=scope=="own" ? :circle : :diamond,markersize=10)
 end
 a.xticklabelsize=27;a.yticklabelsize=27;a.xlabelsize=26;a.xlabel="Whole-run change (%)";a.ytickformat=Makie.automatic;a.yticks=(1:5,lagindex==1 ? names : fill("",5));ylims!(a,.5,5.5);a.yreversed=true;xlims!(a,min(-105.,low-3),max(3.,high+3));a.xticks=[-100,-50,0]
 savepanel(f,"dynamics_lag$(lagindex)_whole")
end
checks["joint_lag_means_match_original"]=true
# Separate supplementary matched-event diagnostic: time-resolved contrasts, not branch envelopes.
events=rows(joinpath(root,"tables/fork_events.csv"));contrasts=rows(joinpath(root,"tables/fork_contrasts.csv"))
choices=[("full_minus_neither",0,0,gray),("full_minus_boundary",1,0,gold),("full_minus_replay",0,1,purple)]
for (metric,stem) in [("segment_marginal_w1","w1"),("crps","crps")]
 pooled=Dict{String,Any}()
 for c in cases
  m=Int(TOML.parsefile(joinpath(root,"evidence/cases",c,"selection.toml"))["multiplier"])
  rr=select(events;system=c);ee=sort(unique(Int(n(r["event"])) for r in rr));f,a=panel();low=0.;high=0.;pooled[c]=Dict{String,Any}()
  hlines!(a,[0.];color=gray,linestyle=:dash,linewidth=1.)
  for (key,b,h,color) in choices
   d=Float64[]
   for event in ee
    full=only(filter(r->n(r["event"])==event && n(r["boundary_input"])==1 && n(r["history_replay"])==1,rr))
    other=only(filter(r->n(r["event"])==event && n(r["boundary_input"])==b && n(r["history_replay"])==h,rr))
    push!(d,n(full[metric])-n(other[metric]))
   end
   ref=only(select(contrasts;system=c,metric,contrast=key));@assert isapprox(mean(d),n(ref["mean"]);atol=1e-10)
   q=quantile(d,[.25,.75]);@assert isapprox(q[1],n(ref["q25"]);atol=1e-10) && isapprox(q[2],n(ref["q75"]);atol=1e-10)
   pooled[c][key]=(mean(d),q[1],q[2]);low=min(low,minimum(d));high=max(high,maximum(d));lines!(a,ee.*m,d;color=(color,.75),linewidth=1.7)
  end
  pad=max(.06*(high-low),1e-5);xlims!(a,0,200);a.xticks=[0,100,200];ylims!(a,low-pad,high+pad);c=="thomas16" && (a.xlabel="Correction boundary (base interval)")
  savepanel(f,"matched_$(c)_$(stem)_time")
 end
 f,a=panel(time=false);low=0.;high=0.;vlines!(a,[0.];color=gray,linestyle=:dash)
 for (j,c) in enumerate(cases),(k,(key,b,h,color)) in enumerate(choices)
  mu,lo,hi=pooled[c][key];y=j+(k-2)*.17;lines!(a,[lo,hi],[y,y];color,linewidth=2.3);scatter!(a,[mu],[y];color,markersize=8);low=min(low,lo);high=max(high,hi)
 end
 a.xlabel="Mean paired difference";a.ytickformat=Makie.automatic;a.yticks=(1:5,stem=="w1" ? names : fill("",5));ylims!(a,.5,5.5);a.yreversed=true;pad=max(.06*(high-low),1e-4);xlims!(a,low-pad,high+pad);a.xticks=WilkinsonTicks(3)
 savepanel(f,"matched_$(stem)_whole")
end
checks["matched_means_and_event_quantiles_match_original"]=true
open(joinpath(out,"render_manifest.toml"),"w") do io
 TOML.print(io,Dict("source_sha256"=>bytes2hex(open(sha256,@__FILE__)),"source_csv_sha256"=>hashes,"panel_count"=>length(written),"panels"=>sort(written),"checks"=>checks,"time_line_opacity"=>.75,"no_new_experiments"=>true);sorted=true)
end
println("APPENDIX_TIME_SUMMARY_COMPLETE panels=$(length(written))")
