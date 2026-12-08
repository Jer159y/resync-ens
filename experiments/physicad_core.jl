# Only new treatment-assignment rules. Existing dynamics/replay/scoring are reused.
function pd_rng(seed,event,purpose)
    seed>=0 && event>=1 && purpose>=1 || error("Invalid deterministic stream")
    MersenneTwister(seed+1_000_003event+10_007purpose)
end
function pd_recipients(scores,finite,k,mode;seed,event)
    n=length(scores);length(finite)==n && 0<=k<n || error("Invalid recipient request")
    k==0 && return Int[]
    mode=="blind" && return select_bad(scores,finite,trues(n),k)
    mode=="random" || error("Unknown recipient rule")
    sort(randperm(pd_rng(seed,event,1),n)[1:k])
end
function pd_donors(bad,finite,mode;seed,event)
    b=Set(bad);good=[i for i in eachindex(finite) if !(i in b) && finite[i]]
    isempty(bad) && return Dict{Int,Int}()
    isempty(good) && throw(V4NumericalForecastError("No finite nonrecipient donor"))
    mode=="random" || error("Unknown donor rule")
    rng=pd_rng(seed,event,2);Dict(j=>rand(rng,good) for j in sort(bad))
end
function pd_training_window(train,L,seed,event,member)
    # L driven inputs plus the boundary input, one contiguous original-training window.
    size(train,2)>=L+1 || error("Training data shorter than fixed replay length; no tiling/concatenation")
    start=rand(pd_rng(seed,event,3+member),1:size(train,2)-L)
    start,view(train,:,start:start+L)
end
function pd_member_diagnostics(A,reference,tol)
    D,T,N=size(A);idx=unique(round.(Int,range(1,T;length=min(T,64))))
    map(1:N) do j
        X=view(A,:,:,j);finite=all(isfinite,X);V=Matrix(view(A,:,idx,j))
        amp=finite ? sqrt(mean(abs2,V.-mean(V;dims=2))) : NaN
        (finite=finite,constant=finite&&amp<=tol,
         coordinate_envelope_exceedance=finite ? mean((X.<reference.lo).|(X.>reference.hi)) : NaN)
    end
end
