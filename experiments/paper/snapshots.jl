# Recompute only the endpoint used in Figure4, retaining no native forecast archive.
function snapshot_xy(id,X)
 if id=="ks200"
  dx=22/size(X,1)
  return [(sqrt(mean(abs2,view(X,:,j))),sqrt(mean(abs2,(circshift(X[:,j],-1).-circshift(X[:,j],1))./(2dx)))) for j in axes(X,2)]
 end
 inds=id=="cdv" ? (1,4) : id=="rp20" ? (1,11) : (1,2)
 [(X[inds[1],j],X[inds[2],j]) for j in axes(X,2)]
end
function reproduce_snapshots(id)
 a=ro_inputs(id;role="snapshot_reproduction");sel=TOML.parsefile(joinpath(ro_dir(id),"selection.toml"));m=sel["multiplier"]
 for (policy,k,seed) in [("no_correction",0,0),("resync",sel["k"],2026121401)]
  ctx=ro_context(a,joinpath(ro_dir(id),"test_physical.jld2"),a.spec["sync_len"]+1;bases=200,m)
  points=Ref{Any}(nothing)
  function observe(event,AZ,BZ,bad)
   if event==ctx.n_segments;points[]=snapshot_xy(id,BZ[:,end,:].*a.sd.+a.mu);end
  end
  out=joinpath(ro_dir(id),"snapshot_reproduction",policy)
  isfile(joinpath(out,"complete.toml"))&&error("Use fresh snapshot_reproduction output so the endpoint observer is executed")
  pd_rollout(a,ctx,out;k,m,seed,donor="random",replay=k==0 ? "none" : "full",boundary=k>0,record_copy=k>0,diagnostic_sink=observe)
  check_published(id,out,policy,seed)
  points[]===nothing&&error("Endpoint not observed")
  paper1_csv(joinpath(out,"snapshot.csv"),[(slot=j,model_id=ctx.member_ids[j],x=p[1],y=p[2]) for (j,p) in enumerate(points[])])
  expected=control_csv(joinpath(@__DIR__,"../../data/snapshots",id,policy*"_returned.csv"))
  @assert maximum(max(abs(control_num(expected[j][:x])-p[1]),abs(control_num(expected[j][:y])-p[2])) for (j,p) in enumerate(points[]))<1e-9
  println("SNAPSHOT_REPRODUCED ",id," ",policy);flush(stdout)
  ctx=nothing;GC.gc()
 end
end
reproduce_snapshots(id)
