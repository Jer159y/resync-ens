# Scientific plots from compact completed metrics only; panel letters belong to LaTeX.
ENV["HEADLESS"]="true"
using CairoMakie,DelimitedFiles,Statistics,TOML,SHA,Printf
root,out=abspath.(ARGS[1:2]);mkpath(out);ev=joinpath(root,"evidence");tab=joinpath(root,"tables")
snaproot=length(ARGS)>=3 ? abspath(ARGS[3]) : joinpath(root,"snapshots")
const cases=["duffing","cdv","ks200","rp20","thomas16"]
const names=Dict("duffing"=>"Duffing","cdv"=>"Charney–DeVore","ks200"=>"Kuramoto–Sivashinsky","rp20"=>"QG","thomas16"=>"Thomas")
const rust="#B36145";const teal="#237E91";const gray="#727C83";const purple="#8E6B9E";const gold="#D39B3F"
num(x)=x isa Number ? Float64(x) : parse(Float64,string(x))
function csvrows(p)
 a,h=readdlm(p,',',Any,'\n';header=true)
 [Dict(string(h[1,j])=>a[i,j] for j in axes(a,2)) for i in axes(a,1)]
end
col(rows,k)=[num(r[k]) for r in rows]
matchrows(rows;kwargs...)=filter(r->all(v isa Number ? num(r[string(k)])==Float64(v) : string(r[string(k)])==string(v) for (k,v) in kwargs),rows)
function panel(;w=420,h=210,xlabel="",ylabel="",zero=true)
 f=Figure(size=(w,h),fontsize=18,figure_padding=(5,22,8,30))
 a=Axis(f[1,1],xlabel=xlabel,ylabel=ylabel,xticklabelsize=17,yticklabelsize=17,xgridvisible=false,ygridcolor=(:gray,.13),
  yticks=WilkinsonTicks(3),ytickformat=values->[abs(v)>=100 ? @sprintf("%.0f",v) : @sprintf("%.2g",v) for v in values])
 hidespines!(a,:t,:r);f,a
end
const written=Set{String}()
function finish(f,stem)
 push!(written,stem*".pdf")
 save(joinpath(out,stem*".pdf"),f)
end
primary=csvrows(joinpath(tab,"primary.csv"));factorial=csvrows(joinpath(tab,"factorial.csv"));fork=csvrows(joinpath(tab,"fork_events.csv"))
for c in cases
 ref=TOML.parsefile(joinpath(ev,"inputs",c,"reference.toml"));sref=ref["spread_reference"]
 base=joinpath(ev,"cases",c,"test")
 clim=csvrows(joinpath(root,"climatology",c,"climatology.csv"))[1:200]
 for metric in ["w1","spread","crps"]
  stem=metric=="w1" ? "distribution_windows" : "base_windows";key=metric=="w1" ? "stop_base" : "base_index"
  b=csvrows(joinpath(base,"no_correction/seed0/effective_"*stem*".csv"))
  rr=[csvrows(joinpath(base,"resync/seed$s/effective_"*stem*".csv")) for s in [2026121401,2026121402,2026121403]]
  x=col(b,key);ys=hcat([col(r,metric) for r in rr]...);avg=vec(mean(ys;dims=2));lo=vec(minimum(ys;dims=2));hi=vec(maximum(ys;dims=2))
  f,a=panel(xlabel=c=="thomas16" ? "Base interval" : "")
  band!(a,x,lo,hi;color=(teal,.2));lines!(a,x,col(b,metric);color=rust,linewidth=2.1)
  lines!(a,x,avg;color=teal,linewidth=2.2)
  if metric=="spread";hlines!(a,[sref];color="#39434B",linestyle=:dash,linewidth=2.3);end
  if metric=="crps";lines!(a,col(clim,"base_index"),col(clim,"calibration_cdf_crps");color="#39434B",linestyle=:dot,linewidth=2.3);end
  xlims!(a,0,200);a.xticks=[0,100,200];ylims!(a,0,1.06*max(maximum(col(b,metric)),maximum(hi)))
  finish(f,"timeline_$(c)_$(metric)")
 end
 # Fixed model-slot schedule and distribution of correction counts.
 sched=csvrows(joinpath(base,"resync/seed2026121401/correction_schedule.csv"));nevents=maximum(Int.(col(sched,"event")));H=zeros(nevents,300)
 for r in sched;H[Int(num(r["event"])),Int(num(r["slot"]))]=1;end
 # Tall, identical plotting heights make the model-slot coordinates coincide exactly.
 for kind in ["schedule","counts"]
  w=kind=="schedule" ? 360 : 180
  f=Figure(size=(w,480),fontsize=30,figure_padding=(6,28,18,35))
  # Match physical vertical bounds to the 420×325 snapshot canvases in LaTeX.
  yscale=480/325
  bounds=kind=="schedule" ? BBox(94,320,70yscale,305yscale) : BBox(10,140,70yscale,305yscale)
  a=Axis(f;bbox=bounds,xlabel="",
   ylabel=kind=="schedule" ? "Model slot" : "",yticks=[1,150,300],
   ylabelsize=34,xticklabelsize=31,yticklabelsize=31,xgridvisible=false,ygridvisible=false)
  hidespines!(a,:t,:r)
  if kind=="schedule"
   heatmap!(a,((1:nevents).-0.5).*(200/nevents),1:300,H;colormap=[:white,rust],colorrange=(0,1),interpolate=false)
   snapshot_time=get(TOML.parsefile(joinpath(snaproot,c,"complete.toml")),"snapshot_base_time",39.5)
   vlines!(a,[snapshot_time];color=:black,linestyle=:dot,linewidth=.9)
   a.xticks=[0,100,200];xlims!(a,0,200)
  else
   counts=vec(sum(H;dims=1));barplot!(a,1:300,100 .* counts ./ nevents;direction=:x,color=teal,width=1.0,gap=0)
   hideydecorations!(a);a.xticks=[0,50,100];xlims!(a,0,100)
  end
  ylims!(a,.5,300.5);finish(f,"allocation_$(c)_$(kind)")
 end
end
# One shared axis per estimand; marker identity denotes the component added.
shortnames=["Duffing","CDV","KS","QG","Thomas"]
for kind in ["repeated","fork"]
 f,a=panel(w=620,h=380,xlabel="Change in own W1 (%)")
 vlines!(a,[0.];color=gray,linestyle=:dash,linewidth=1)
 for (j,c) in enumerate(cases),(i,cond) in enumerate(["b1_r0","b0_r1"])
  if kind=="repeated"
   full=num(only(matchrows(factorial;system=c,condition="b1_r1",scope="own"))["w1"])
   old=num(only(matchrows(factorial;system=c,condition=cond,scope="own"))["w1"])
   @assert old>0;vv=[100*(full/old-1)]
  else
   b=parse(Int,string(cond[2]));h=parse(Int,string(cond[5]))
   full=matchrows(fork;system=c,boundary_input=1,history_replay=1)
   old=matchrows(fork;system=c,boundary_input=b,history_replay=h)
   byevent=Dict(Int(num(r["event"]))=>num(r["segment_marginal_w1"]) for r in old)
   @assert length(full)==length(old) && all(>(0),Base.values(byevent))
   vv=[100*(num(r["segment_marginal_w1"])/byevent[Int(num(r["event"]))]-1) for r in full]
  end
  y=j+(i==1 ? -.13 : .13);color=i==1 ? purple : gold
  if kind=="fork";q=quantile(vv,[.25,.75]);lines!(a,q,[y,y];color,linewidth=3);end
  scatter!(a,[mean(vv)],[y];color,marker=i==1 ? :circle : :diamond,markersize=13)
 end
 a.ytickformat=Makie.automatic;a.yticks=(1:5,shortnames);a.yticklabelspace=115.0
 xlims!(a,-105,35);a.xticks=[-100,-50,0];ylims!(a,.5,5.5);a.yreversed=true
 finish(f,"mechanism_summary_$(kind)")
end
# Fixed-time main-test snapshots; all 300 members, shared axes within each system.
for c in cases
 sd=joinpath(snaproot,c);@assert TOML.parsefile(joinpath(sd,"complete.toml"))["status"]=="complete"
 ref=csvrows(joinpath(sd,"reference.csv"));truth=only(csvrows(joinpath(sd,"truth.csv")))
 rows=[csvrows(joinpath(sd,pol*"_returned.csv")) for pol in ["no_correction","resync"]]
 @assert all(length(r)==300 && all(isfinite,col(r,"x")) && all(isfinite,col(r,"y")) for r in rows)
 xx=vcat(col(ref,"x"),col(rows[1],"x"),col(rows[2],"x"),[num(truth["x"])])
 yy=vcat(col(ref,"y"),col(rows[1],"y"),col(rows[2],"y"),[num(truth["y"])])
 lohi(v)=begin lo,hi=extrema(v);pad=.06*max(hi-lo,1e-10);(lo-pad,hi+pad) end
 labels=c=="duffing" ? ("q","v") : c=="cdv" ? ("x₁","x₄") : c=="rp20" ? ("ψ₁","θ₁") : c=="ks200" ? ("RMS(u)","RMS(∂u/∂x)") : ("x₁","x₂")
 for (j,pol) in enumerate(["no_correction","resync"])
  f=Figure(size=(420,325),fontsize=18)
  a=Axis(f;bbox=BBox(90,400,70,305),xlabel=labels[1],ylabel=labels[2],
   xticklabelsize=21,yticklabelsize=21,xlabelsize=23,ylabelsize=23,
   xgridvisible=false,ygridcolor=(:gray,.13),yticks=WilkinsonTicks(3))
  hidespines!(a,:t,:r)
  scatter!(a,col(ref,"x"),col(ref,"y");color=(gray,.15),markersize=3,rasterize=true)
  scatter!(a,col(rows[j],"x"),col(rows[j],"y");color=(j==1 ? rust : teal,.7),markersize=6)
  scatter!(a,[num(truth["x"])],[num(truth["y"])];color=:black,marker=:cross,markersize=11,strokewidth=1)
  xlims!(a,lohi(xx)...);ylims!(a,lohi(yy)...);a.xticks=WilkinsonTicks(3);a.yticks=WilkinsonTicks(3)
  detailx=vcat(col(ref,"x"),col(rows[2],"x"),[num(truth["x"])])
  detaily=vcat(col(ref,"y"),col(rows[2],"y"),[num(truth["y"])])
  compression=max((maximum(xx)-minimum(xx))/max(maximum(detailx)-minimum(detailx),1e-10),
   (maximum(yy)-minimum(yy))/max(maximum(detaily)-minimum(detaily),1e-10))
  if j==2 && compression>=4
   inset_bounds=c=="duffing" ? BBox(240,395,88,189) : BBox(240,395,193,294)
   z=Axis(f;bbox=inset_bounds,title="Detail",titlesize=18,
    xticklabelsize=16,yticklabelsize=16,xticks=WilkinsonTicks(2),yticks=WilkinsonTicks(2),
    backgroundcolor=:white,xgridvisible=false,ygridvisible=false)
   scatter!(z,col(ref,"x"),col(ref,"y");color=(gray,.16),markersize=2,rasterize=true)
   scatter!(z,col(rows[2],"x"),col(rows[2],"y");color=(teal,.7),markersize=3)
   scatter!(z,[num(truth["x"])],[num(truth["y"])];color=:black,marker=:cross,markersize=7)
   xlims!(z,lohi(detailx)...);ylims!(z,lohi(detaily)...)
  end
  finish(f,"snapshot_$(c)_$(pol)")
 end
end
# Separate improvement against no correction from residual discrepancy against truth checks.
dyn=csvrows(joinpath(tab,"dynamics.csv"))
for c in cases,normalizer in ["baseline","reference"]
 f,a=panel(w=500,h=170)
 upper=1.08
 for (scope,color,offset) in [("own",rust,-.065),("returned",teal,.065)]
  rs=matchrows(dyn;system=c,scope=scope,policy="resync");lags=sort(unique(Int.(col(rs,"lag_steps"))))
  for (i,lag) in enumerate(lags)
   b=only(filter(r->num(r["lag_steps"])==lag,matchrows(dyn;system=c,scope=scope,policy="no_correction")))
   denom=num(b[normalizer=="baseline" ? "mean" : "reference_median"])
   vals=[num(r["mean"])/denom for r in rs if num(r["lag_steps"])==lag]
   x=i+offset;lines!(a,[x,x],[minimum(vals),maximum(vals)];color,linewidth=2)
   scatter!(a,[x],[mean(vals)];color,marker=scope=="own" ? :circle : :diamond,markersize=9)
   upper=max(upper,1.12*maximum(vals))
  end
 end
 hlines!(a,[1.];color=gray,linestyle=:dash)
 a.xticks=(1:4,["State","0.02","0.10","0.25"])
 a.xlabel=c=="thomas16" ? "Lag / base interval" : ""
 a.xticklabelsize=20;a.yticklabelsize=20;a.xlabelsize=22
 ylims!(a,0,upper);xlims!(a,.7,4.3)
 finish(f,"dynamics_$(c)_$(normalizer)")
end
# Long Duffing quality and recorded operational time.
for metric in ["w1","spread","crps"],kind in ["comparison","detail"]
 f,a=panel(xlabel="Base interval");stem=metric=="w1" ? "distribution_windows" : "base_windows";key=metric=="w1" ? "stop_base" : "base_index"
 for (pol,color) in [("none",rust),("full",teal)]
  kind=="detail" && pol=="none" && continue
  r=csvrows(joinpath(ev,"cases/duffing/long",pol,"seed2026121401/effective_"*stem*".csv"))
  lines!(a,col(r,key),col(r,metric);color,linewidth=1.8)
 end
 metric=="spread" && hlines!(a,[TOML.parsefile(joinpath(ev,"inputs/duffing/reference.toml"))["spread_reference"]];color=gray,linestyle=:dash)
 vlines!(a,[200];color=gray,linestyle=:dot);a.xticks=[0,500,1000];xlims!(a,0,1000);kind=="comparison" && ylims!(a,0,nothing)
 finish(f,"long_$(kind)_$(metric)")
end
for kind in ["cumulative","interval"]
 f,a=panel(w=510,h=230,xlabel="Base interval",ylabel=kind=="cumulative" ? "Recorded time (h)" : "Interval time (s)")
 for (pol,color) in [("none",rust),("full",teal)]
  r=csvrows(joinpath(ev,"cases/duffing/long",pol,"seed2026121401/timing.csv"))
  v=col(r,kind=="cumulative" ? "cumulative_rollout_seconds" : "rollout_seconds");kind=="cumulative" && (v./=3600)
  lines!(a,col(r,"stop_base"),v;color,linewidth=1.8)
 end
 a.xticks=[0,500,1000];xlims!(a,0,1000);ylims!(a,0,nothing);finish(f,"long_cost_$(kind)")
end
# Ordered replay-length settings; categorical horizontal spacing is explicit.
lens=csvrows(joinpath(tab,"history_length.csv"))
for c in cases,metric in ["w1","spread","crps","operation_minutes"]
 f,a=panel(w=350,h=220,xlabel=c=="thomas16" ? "History length" : "");a.yticklabelsize=21;a.xlabelsize=21
 rs=matchrows(lens;system=c,scope="returned");sort!(rs;by=r->num(r["steps"]))
 if !isempty(rs)
  n=length(rs);scatterlines!(a,1:n,col(rs,metric);color=teal,linewidth=1.8,markersize=7)
  # Full-history reference from the six-thread, scalar-identical full factorial parent.
  if metric=="operation_minutes"
   rr=csvrows(joinpath(ev,"cases",c,"factorial/b1_r1/seed2026121401/timing.csv"));full=sum(col(rr,"rollout_seconds"))/60
  else
   full=num(only(matchrows(primary;system=c,policy="resync",scope="returned"))[metric*"_mean"])
  end
  # First seed is used for these descriptive curves; do not use a three-seed mean as its reference.
  if metric!="operation_minutes"
   full=num(only(csvrows(joinpath(ev,"cases",c,"test/resync/seed2026121401/returned_summary.csv")))[metric])
  end
  scatter!(a,[26],[full];color=teal,marker=:diamond,markersize=11)
  a.title=n==25 ? "" : "Partial: $n / 25"
 else
  text!(a,13.,.5;text="Pending",align=(:center,:center),color=gray,fontsize=20);ylims!(a,0,1)
 end
 a.xticks=([1,5,11,17,23,26],["1 step","1/8","1","8","64","Full"]);a.xticklabelrotation=pi/4;a.xticklabelsize=21
 xlims!(a,0,27)
 if metric=="spread"
  hlines!(a,[1.];color=gray,linestyle=:dash,linewidth=1.2)
  upper=isempty(rs) ? 1.1 : max(1.1,1.06*max(maximum(col(rs,metric)),full))
  ylims!(a,0,upper)
 else
  ylims!(a,0,isempty(rs) ? 1.0 : 1.08*max(maximum(col(rs,metric)),full))
 end
 finish(f,"length_$(c)_$(metric)")
end
# Appendix mechanism controls: complete absolute outcomes and paired event contrasts.
controls=csvrows(joinpath(tab,"controls.csv"));contrasts=csvrows(joinpath(tab,"fork_contrasts.csv"))
for c in cases,metric in ["w1","spread","crps"]
 f,a=panel(w=500,h=240);upper=0.
 for (scope,color,offset) in [("own",rust,-.10),("returned",teal,.10)]
  baseline=num(only(matchrows(primary;system=c,policy="no_correction",scope=scope))[metric*"_mean"])
  vals=vcat(baseline,[num(only(matchrows(factorial;system=c,condition=cond,scope=scope))[metric]) for cond in ["b1_r0","b0_r1","b1_r1"]])
  upper=max(upper,maximum(vals));scatter!(a,vals,(1:4).+offset;color,marker=scope=="own" ? :circle : :diamond,markersize=11)
 end
 a.ytickformat=Makie.automatic;a.yticks=(1:4,metric=="w1" ? ["No correction","Boundary input","History replay","Resync"] : fill("",4))
 a.yticklabelsize=16
 metric=="spread" && vlines!(a,[1.];color=gray,linestyle=:dash)
 xlims!(a,0,1.08*max(upper,metric=="spread" ? 1. : 0.));ylims!(a,.5,4.5);a.yreversed=true
 finish(f,"factorial_$(c)_$(metric)")
end
# Paired assignment-seed ratios, computed before summarization (not ratios of means).
runs=csvrows(joinpath(root,"run_summaries.csv"))
function seedrun(c,stage,path,scope)
 only(matchrows(runs;system=c,stage,path,scope))
end
for metric in ["w1","spread_loss","crps"]
 for kind in ["recipient","source"]
  f,a=panel(w=420,h=330,xlabel=kind=="recipient" ? "Change from random recipients (%)" : "Change from peer history (%)")
  low=0.;high=0.;vlines!(a,[0.];color=gray,linestyle=:dash)
  for (j,c) in enumerate(cases)
   for (scope,color,offset) in (kind=="recipient" ? [("own",rust,-.12),("returned",teal,.12)] : [("own",purple,0.)])
    vv=Float64[]
    for seed in [2026121401,2026121402,2026121403]
     if kind=="recipient"
      new=seedrun(c,"test","test/resync/seed$seed",scope)
      old=seedrun(c,"recipient","recipient/random/seed$seed",scope)
     else
      new=seedrun(c,"history_source","history_source/training/seed$seed",scope)
      old=seedrun(c,"history_source","history_source/recent/seed$seed",scope)
     end
     @assert num(old[metric])>0
     push!(vv,100*(num(new[metric])/num(old[metric])-1))
    end
    y=j+offset;low=min(low,minimum(vv));high=max(high,maximum(vv))
    lines!(a,[minimum(vv),maximum(vv)],[y,y];color,linewidth=3)
    scatter!(a,[mean(vv)],[y];color,marker=scope=="returned" ? :diamond : :circle,markersize=12)
   end
  end
  a.ytickformat=Makie.automatic;a.yticks=(1:5,metric=="w1" ? shortnames : fill("",5));a.yticklabelsize=20
  ylims!(a,.5,5.5);a.yreversed=true
  pad=max((high-low)*.12,.04);xlims!(a,low-pad,high+pad);a.xticks=sort(unique(vcat([round(low;sigdigits=2),0.], high>0.12*(high-low) ? [round(high;sigdigits=2)] : Float64[])))
  finish(f,"$(kind)_summary_$(metric)")
 end
end
for c in cases,(metric,stem) in [("segment_marginal_w1","w1"),("crps","crps")]
 f,a=panel(w=580,h=245,xlabel=c=="thomas16" ? "Next-segment score difference" : "")
 vlines!(a,[0.];color=gray,linestyle=:dash,linewidth=1)
 for (i,contrast) in enumerate(["full_minus_neither","full_minus_boundary","full_minus_replay","interaction"])
  r=only(matchrows(contrasts;system=c,metric,contrast));v=num(r["mean"]);color=v<=0 ? teal : rust
  lines!(a,[num(r["q25"]),num(r["q75"])],[i,i];color,linewidth=3)
  scatter!(a,[v],[i];color,markersize=10)
 end
 a.ytickformat=Makie.automatic;a.yticks=(1:4,["vs no state correction","vs boundary input","vs history replay","Interaction"]);a.yticklabelsize=15;a.yreversed=true
 ylims!(a,.5,4.5);a.yreversed=true;finish(f,"event_$(c)_$(stem)")
end
# Crossed model-realization/physical-start checks: six paired outcomes, not six iid cells.
rp=csvrows(joinpath(tab,"replication_pairs.csv"));rs=csvrows(joinpath(tab,"replication_summary.csv"))
for metric in ["w1","spread_loss","crps"]
 f,a=panel(w=420,h=340,xlabel="Resync change (%)");low=0.;high=0.
 vlines!(a,[0.];color=gray,linestyle=:dash,linewidth=1)
 for (j,c) in enumerate(cases)
  rr=matchrows(rp;system=c,scope="returned",metric);@assert length(rr)==6
  banks=sort(unique(Int.(col(rr,"bank_seed"))));starts=sort(unique(Int.(col(rr,"physical_seed"))))
  for r in rr
   bi=findfirst(==(Int(num(r["bank_seed"]))),banks);pi=findfirst(==(Int(num(r["physical_seed"]))),starts)
   y=j+(bi-2)*.16+(pi-1.5)*.08;v=num(r["relative_change_pct"])
   scatter!(a,[v],[y];color=pi==1 ? teal : gold,marker=[:circle,:rect,:utriangle][bi],markersize=8)
   low=min(low,v);high=max(high,v)
  end
  r=only(matchrows(rs;system=c,scope="returned",metric));lo=num(r["relative_pct_bootstrap_low"]);hi=num(r["relative_pct_bootstrap_high"])
  lines!(a,[lo,hi],[j,j];color=:black,linewidth=2)
  scatter!(a,[num(r["relative_pct_mean"])],[j];color=:black,marker=:diamond,markersize=8)
  low=min(low,lo);high=max(high,hi)
 end
 a.ytickformat=Makie.automatic;a.yticks=(1:5,metric=="w1" ? shortnames : fill("",5));a.yticklabelsize=20
 ylims!(a,.5,5.5);a.yreversed=true
 pad=max(.07*(high-low),.2);xlims!(a,low-pad,high+pad);a.xticks=metric=="crps" ? [-50,-25,0] : [-100,-50,0]
 finish(f,"replication_$(metric)")
end

# Auxiliary scores: visualize previously tabulated evidence without new simulations.
for view in ["comparison","detail"]
 f,a=panel(w=500,h=330,xlabel="CRPS relative to climatology (%)")
 vlines!(a,[0.];color=gray,linestyle=:dash,linewidth=1)
 for (j,c) in enumerate(cases)
  cc=csvrows(joinpath(root,"climatology",c,"climatology.csv"))[1:200]
  reference=mean(col(cc,"calibration_cdf_crps"));iid=100*(mean(col(cc,"expected_iid300_crps"))/reference-1)
  scatter!(a,[iid],[j+.20];marker=:vline,color=gray,markersize=15)
  for (pol,color,offset) in [("no_correction",rust,-.12),("resync",teal,.06)]
   view=="detail" && pol=="no_correction" && continue
   r=only(matchrows(primary;system=c,policy=pol,scope="returned"))
   vals=[100*(num(r["crps_"*k])/reference-1) for k in ["minimum","maximum","mean"]]
   lines!(a,vals[1:2],fill(j+offset,2);color,linewidth=2.4)
   scatter!(a,[vals[3]],[j+offset];color,marker=pol=="resync" ? :diamond : :circle,markersize=11)
  end
 end
 a.ytickformat=Makie.automatic;a.yticks=(1:5,view=="comparison" ? shortnames : fill("",5));ylims!(a,.5,5.5);a.yreversed=true
 view=="comparison" ? xlims!(a,-3,122) : xlims!(a,-.7,2.2)
 a.xticks=view=="comparison" ? [0,50,100] : [-.5,0,1,2]
 finish(f,"aux_climatology_$(view)")
end
for metric in ["coverage90","coverage90_absdev","dimension","eligible"]
 f,a=panel(w=500,h=330,xlabel=metric=="coverage90" ? "Coverage (%)" : metric=="coverage90_absdev" ? "Coverage deviation (pp)" : metric=="dimension" ? "Effective dimension / reference" : "Eligible members")
 if metric=="coverage90";vlines!(a,[90.];color=gray,linestyle=:dash);xlims!(a,80,102);a.xticks=[80,90,100]
 elseif metric=="coverage90_absdev";xlims!(a,0,15);a.xticks=[0,5,10,15]
 elseif metric=="dimension";vlines!(a,[1.];color=gray,linestyle=:dash);xlims!(a,0,2.5);a.xticks=[0,1,2]
 else;vlines!(a,[300.];color=gray,linestyle=:dash);xlims!(a,0,315);a.xticks=[0,150,300]
 end
 for (j,c) in enumerate(cases)
  ref=TOML.parsefile(joinpath(ev,"inputs",c,"reference.toml"))
  dimref=haskey(ref,"summaries") ? ref["summaries"]["effective_dimension"]["median"] : TOML.parsefile(joinpath(root,"auxiliary_reference",c,"dimension_reference.toml"))["median"]
  for (pol,scope,color,offset,marker) in [("no_correction","returned",gray,-.18,:xcross),("resync","own",rust,0.,:circle),("resync","returned",teal,.18,:diamond)]
   # No-correction full-population dimension is undefined in all five cases.
   metric=="dimension" && pol=="no_correction" && continue
   r=only(matchrows(primary;system=c,policy=pol,scope=scope))
   key=metric=="dimension" ? "effective_dimension" : metric=="eligible" ? "mean_eligible_members" : metric
   scale=metric=="dimension" ? 1/dimref : metric=="eligible" ? 1. : 100.
   v=scale*num(r[key*"_mean"])
   if isfinite(v)
    lo=scale*num(r[key*"_minimum"]);hi=scale*num(r[key*"_maximum"])
    isfinite(lo)&&isfinite(hi)&&lines!(a,[lo,hi],fill(j+offset,2);color,linewidth=2.3)
    scatter!(a,[v],[j+offset];color,marker,markersize=11)
   else
    text!(a,.12,j+offset;text="undefined",align=(:left,:center),color,fontsize=13)
   end
  end
 end
 a.ytickformat=Makie.automatic;a.yticks=(1:5,metric in ["coverage90","dimension"] ? shortnames : fill("",5));ylims!(a,.5,5.5);a.yreversed=true
 finish(f,"aux_$(metric)")
end

# This directory contains generated paper panels only; retire superseded generated layouts.
for name in readdir(out)
 endswith(name,".pdf") && !(name in written) && rm(joinpath(out,name))
end
open(joinpath(out,"render_manifest.toml"),"w") do io
 TOML.print(io,Dict("plot_source_sha256"=>bytes2hex(open(sha256,@__FILE__)),"metric_axes"=>"linear; length settings categorical, no log versions",
  "panel_letters"=>"LaTeX only","panel_count"=>length(written),
  "snapshot_exporter_sha256"=>TOML.parsefile(joinpath(snaproot,"duffing/complete.toml"))["exporter_sha256"],
  "snapshot_csv_sha256"=>Dict(relpath(joinpath(d,f),snaproot)=>bytes2hex(open(sha256,joinpath(d,f))) for (d,_,files) in walkdir(snaproot) for f in files if endswith(f,".csv") && !occursin("prefix_check",d) && !occursin("verification_runs",d)),"source_packet_manifest_sha256"=>bytes2hex(open(sha256,joinpath(root,"manifest.json")))))
end
println("PAPER_PANELS_COMPLETE ",out)
