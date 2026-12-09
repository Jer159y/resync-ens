using CairoMakie,DelimitedFiles,TOML,SHA
root,out=abspath.(ARGS[1:2]);mkpath(out)
function rows(path)
 a,h=readdlm(path,',',Any,'\n';header=true)
 [Dict(string(h[1,j])=>a[i,j] for j in axes(a,2)) for i in axes(a,1)]
end
num(x)=x isa Number ? Float64(x) : parse(Float64,string(x))
r=rows(joinpath(root,"trajectories.csv"));ref=rows(joinpath(root,"reference.csv"));meta=TOML.parsefile(joinpath(root,"complete.toml"))
@assert meta["donor_rule"]=="uniform_random_from_finite_nonselected_members_excluding_recipient"
@assert meta["parameters_fixed"] && meta["no_correction_anchor_exact"] && !meta["current_output_replacement"]
limits=(-2.,2.,-1.5,1.5)
for (condition,color) in [("initial","#53616B"),("no_correction","#B36145"),("resync","#237E91")]
 rr=filter(x->x["condition"]==condition,r);@assert length(rr)==500
 q=num.([x["q"] for x in rr]);v=num.([x["v"] for x in rr])
 @assert all(limits[1].<=q.<=limits[2]) && all(limits[3].<=v.<=limits[4])
 f=Figure(size=(400,300),fontsize=19,figure_padding=(5,14,10,20))
 a=Axis(f[1,1];xlabel="Position q",ylabel=condition=="initial" ? "Velocity v" : "",limits,xticks=[-2,0,2],yticks=[-1,0,1],xgridvisible=false,ygridvisible=false)
 hidespines!(a,:t,:r)
 scatter!(a,num.([x["q"] for x in ref]),num.([x["v"] for x in ref]);color=(:gray55,.2),markersize=2.5)
 lines!(a,q,v;color,linewidth=1.8)
 save(joinpath(out,condition*".pdf"),f)
end
open(joinpath(out,"render_manifest.toml"),"w") do io
 TOML.print(io,Dict("source_sha256"=>bytes2hex(open(sha256,@__FILE__)),"input_sha256"=>Dict(f=>bytes2hex(open(sha256,joinpath(root,f))) for f in ["trajectories.csv","reference.csv","scores.csv","complete.toml"]),"panel_count"=>3,"shared_limits"=>collect(limits),"donor_seed"=>meta["donor_seed"],"donor"=>meta["donor"],"recipient"=>meta["recipient"]);sorted=true)
end
println("LSTM_RANDOM_PANELS_COMPLETE")
