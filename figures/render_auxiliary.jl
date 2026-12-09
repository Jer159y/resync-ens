using CairoMakie,DelimitedFiles,Statistics,SHA,TOML
root,out=abspath.(ARGS[1:2]);mkpath(out)
a,h=readdlm(joinpath(root,"plot_values.csv"),',',Any,'\n';header=true)
rows=[Dict(string(h[1,j])=>a[i,j] for j in axes(a,2)) for i in axes(a,1)]
n(x)=x isa Number ? Float64(x) : parse(Float64,string(x))
cases=["duffing","cdv","ks200","rp20","thomas16"];names=["Duffing","CDV","KS","QG","Thomas"]
metrics=[("coverage50",50.,"Coverage (%)",100.),("coverage90",90.,"Coverage (%)",100.),("coverage90_absdev",0.,"Absolute deviation (pp)",NaN),("dimension_ratio",1.,"Dimension / reference",NaN),("constant_fraction",0.,"Members flagged (%)",100.),("eligible_members",300.,"Eligible members",300.)]
written=String[]
for (metric,ref,xlabel,upper) in metrics
 f=Figure(size=(530,285),fontsize=22,figure_padding=(5,19,8,17))
 ax=Axis(f[1,1];xlabel,yticks=(1:5,names),yreversed=true,xgridvisible=false,ygridcolor=(:gray,.12),xticks=WilkinsonTicks(4));hidespines!(ax,:t,:r);ylims!(ax,.5,5.5)
 vlines!(ax,[ref];color="#39434B",linewidth=2.,linestyle=:dash)
 if !isfinite(upper)
  values=[n(r["value"]) for r in rows if r["metric"]==metric && isfinite(n(r["value"]))];upper=max(1.2ref,1.12maximum(values),1.)
 end
 xlims!(ax,0,upper)
 for (j,c) in enumerate(cases),(group,color,marker,offset) in [("none","#727C83",:xcross,-.18),("own","#B36145",:circle,0.),("returned","#237E91",:diamond,.18)]
  vals=[n(r["value"]) for r in rows if r["system"]==c && r["metric"]==metric && r["group"]==group]
  @assert length(vals)==(group=="none" ? 1 : 3)
  if all(isfinite,vals)
   lines!(ax,[minimum(vals),maximum(vals)],[j+offset,j+offset];color,linewidth=2.2)
   scatter!(ax,[mean(vals)],[j+offset];color,marker,markersize=12)
  else
   text!(ax,.025upper,j+offset;text="NA",color,fontsize=17,align=(:left,:center))
  end
 end
 path=metric*".pdf";save(joinpath(out,path),f);push!(written,path)
end
open(joinpath(out,"render_manifest.toml"),"w") do io
 TOML.print(io,Dict("source_sha256"=>bytes2hex(open(sha256,@__FILE__)),"values_sha256"=>bytes2hex(open(sha256,joinpath(root,"plot_values.csv"))),"panels"=>written,"panel_count"=>6,"undefined_dimension_not_filtered"=>true,"new_experiments"=>false);sorted=true)
end
println("AUXILIARY_APPENDIX_COMPLETE panels=6")
