using CairoMakie,DelimitedFiles,Statistics,TOML,SHA,Printf
root,out=abspath.(ARGS[1:2]);mkpath(out)
showbranches=!("--policies" in ARGS[3:end])
inputs=Dict{String,String}()
record(path)=(inputs[relpath(path,root)]=bytes2hex(open(sha256,path));path)
function rows(path)
 a,h=readdlm(path,',',Any,'\n';header=true)
 [Dict(string(h[1,j])=>a[i,j] for j in axes(a,2)) for i in axes(a,1)]
end
n(x)=x isa Number ? Float64(x) : parse(Float64,string(x))
cases=["duffing","cdv","ks200","rp20","thomas16"]
checks=Dict{String,Any}()
for c in cases,metric in ["w1","spread","crps"]
 base=joinpath(root,"evidence/cases",c)
 m=Int(TOML.parsefile(joinpath(base,"selection.toml"))["multiplier"])
 f=Figure(size=(470,230),fontsize=19,figure_padding=(5,20,7,25))
 a=Axis(f[1,1];xlabel=c=="thomas16" ? "Base interval" : "",xticks=[0,100,200],xticklabelsize=17,yticklabelsize=17,xgridvisible=false,ygridcolor=(:gray,.13),yticks=WilkinsonTicks(3),ytickformat=vs->[@sprintf("%.3g",v) for v in vs])
 hidespines!(a,:t,:r);upper=metric=="spread" ? 1. : 0.
 # Matched ranges describe four local choices, not variation among policy runs.
 if showbranches && metric!="w1"
  forks=rows(record(joinpath(base,"factorial/b1_r1/seed2026121401/conditional_forks.csv")))
  events=sort(unique(Int(n(r["event"])) for r in forks))
  bx=Float64[];lo=Float64[];hi=Float64[]
  actual=rows(record(joinpath(base,"factorial/b1_r1/seed2026121401/own_base_windows.csv")));delta=Float64[]
  for event in events
   rr=filter(r->Int(n(r["event"]))==event,forks);@assert length(rr)==4
   vals=[n(r[metric]) for r in rr];@assert all(isfinite,vals)
   push!(bx,(event+1)*m);push!(lo,minimum(vals));push!(hi,maximum(vals))
   full=only(filter(r->n(r["boundary_input"])==1 && n(r["history_replay"])==1,rr))
   own=actual[event*m+1:(event+1)*m]
   score=metric=="spread" ? sqrt(mean(n(r["spread"])^2 for r in own)) : mean(n(r["crps"]) for r in own)
   push!(delta,abs(score-n(full[metric])))
  end
  @assert maximum(delta)<1e-11
  checks[c*"_"*metric]=Dict("maximum_parent_branch_difference"=>maximum(delta),"events"=>length(events),"window_base_intervals"=>m)
  band!(a,bx,lo,hi;color=("#626D78",.16));upper=max(upper,maximum(hi))
 end
 for (condition,color,style) in [("no_correction","#B36145",:solid),("b1_r0","#B08B35",:dash),("b0_r1","#8E6B9E",:dashdot),("b1_r1","#237E91",:solid)]
  path=condition=="no_correction" ? joinpath(base,"test/no_correction/seed0") : joinpath(base,"factorial",condition,"seed2026121401")
  if metric=="w1"
   rs=rows(record(joinpath(path,"own_distribution_windows.csv")));x=n.([r["stop_base"] for r in rs]);y=n.([r["w1"] for r in rs])
  else
   rs=rows(record(joinpath(path,"own_base_windows.csv")));@assert length(rs)==200
   x=Float64[];y=Float64[]
   stride=showbranches ? m : 1
   for j in 1:stride:200
    b=rs[j:j+stride-1];push!(x,j+stride-1);push!(y,metric=="spread" ? sqrt(mean(n(r["spread"])^2 for r in b)) : mean(n(r["crps"]) for r in b))
   end
  end
  @assert all(isfinite,y);upper=max(upper,maximum(y));lines!(a,x,y;color=(color,.75),linestyle=style,linewidth=2.3)
 end
 metric=="spread" && hlines!(a,[1.];color="#39434B",linestyle=:dot,linewidth=1.5)
 xlims!(a,0,200);ylims!(a,0,1.06upper)
 save(joinpath(out,"$(c)_$(metric).pdf"),f)
end
open(joinpath(out,"render_manifest.toml"),"w") do io
 TOML.print(io,Dict("source_sha256"=>bytes2hex(open(sha256,@__FILE__)),"panel_count"=>15,"line_opacity"=>.75,"show_matched_branches"=>showbranches,"source_csv_sha256"=>inputs,"matched_parent_alignment"=>checks,"band_definition"=>"min-max over the four matched current-event branches under the full Resync parent; no confidence claim","w1_band_omitted"=>"policy W1 uses ten base intervals; conditional branch W1 one correction segment");sorted=true)
end
println("TIME_TRIAL_COMPLETE")
