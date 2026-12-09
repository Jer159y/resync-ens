using CairoMakie,DelimitedFiles,Statistics
root,out=abspath.(ARGS[1:2]);mkpath(out)
function rows(path)
    a,h=readdlm(path,',',Any,'\n';header=true)
    [Dict(string(h[1,j])=>a[i,j] for j in axes(a,2)) for i in axes(a,1)]
end
n(x)=x isa Number ? Float64(x) : parse(Float64,string(x))
r=rows(joinpath(root,"summary.csv"));names=string.([x["name"] for x in r]);rust="#B36145";teal="#237E91"
function panel(xlabel,upper)
    f=Figure(size=(490,285),fontsize=19,figure_padding=(5,18,6,13))
    a=Axis(f[1,1];xlabel,yticks=(1:5,names),yreversed=true,xgridvisible=false,ygridcolor=(:gray,.1),xticks=WilkinsonTicks(4))
    hidespines!(a,:t,:r);ylims!(a,.5,5.5);xlims!(a,0,upper);f,a
end
f,a=panel("Endpoint error ratio",18.);vlines!(a,[16.];color=:gray40,linestyle=:dash)
for (j,x) in enumerate(r)
    v=n(x["median_endpoint_refinement_ratio"])
    if isfinite(v);scatter!(a,[v],[j];color=teal,markersize=13)
    else;text!(a,1.,j;text="Roundoff-limited",fontsize=15,align=(:left,:center));end
end
save(joinpath(out,"short_ratio.pdf"),f)
f,a=panel("Whole-period marginal W1",.09)
for (j,x) in enumerate(r)
    scatter!(a,[n(x["full_period_W1_h_h4"])],[j-.1];color=rust,marker=:circle,markersize=11)
    scatter!(a,[n(x["full_period_W1_h2_h4"])],[j+.1];color=teal,marker=:rect,markersize=11)
end
save(joinpath(out,"long_distribution.pdf"),f)
f,a=panel("Coordinate-mean difference (RMS)",.1)
for (j,x) in enumerate(r);scatter!(a,[n(x["RMS_mean_difference_h_h4"])],[j];color=rust,markersize=12);end
save(joinpath(out,"long_means.pdf"),f)
ks=rows(joinpath(root,"KS_spatial_summary.csv"))
f=Figure(size=(490,285),fontsize=19,figure_padding=(4,18,6,13))
a=Axis(f[1,1];xlabel="Whole-period marginal W1",yticks=(1:4,["64 vs 128","64 vs 256","128 vs 256","64: padded vs original"]),yreversed=true,xgridvisible=false,ygridcolor=(:gray,.1),xticks=WilkinsonTicks(4))
hidespines!(a,:t,:r);ylims!(a,.5,4.5);xlims!(a,0,.09)
for (j,x) in enumerate(ks);scatter!(a,[n(x["full_period_W1"])],[j];color=teal,markersize=12);end
save(joinpath(out,"KS_spatial.pdf"),f)
