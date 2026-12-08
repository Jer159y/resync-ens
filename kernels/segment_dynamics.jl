module ResyncSegmentDynamics
using Random, LinearAlgebra, Statistics
export projections, sliced_w1, window_starts, sampled_features, reference_features,
       phasebin, phase_shuffle, eligible_lags

"Fixed unit directions, shared by policies. This finite projection diagnostic is not full W1."
function projections(d::Int,p::Int,seed::Int)
    d>0 && p>0 || throw(ArgumentError("Positive dimensions required"))
    U=randn(MersenneTwister(seed),d,p)
    U ./ sqrt.(sum(abs2,U;dims=1))
end
function w1sorted(a,b)
    n=length(a);m=length(b);i=j=1;left=total=0.
    while i<=n && j<=m
        ca=i/n;cb=j/m;right=min(ca,cb)
        total+=(right-left)*abs(a[i]-b[j]);left=right
        ca<=right && (i+=1);cb<=right && (j+=1)
    end
    total
end
function sliced_w1(X::AbstractMatrix,Y::AbstractMatrix,U::AbstractMatrix)
    size(X,1)==size(Y,1)==size(U,1) || throw(DimensionMismatch("Feature dimensions differ"))
    min(size(X,2),size(Y,2),size(U,2))>0 || throw(ArgumentError("Empty measure"))
    all(isfinite,U) || throw(ArgumentError("Invalid directions"))
    all(isfinite,X) && all(isfinite,Y) || return NaN
    A=transpose(U)*X;B=transpose(U)*Y
    all(isfinite,A) && all(isfinite,B) || return NaN
    mean(w1sorted(sort!(collect(view(A,j,:))),sort!(collect(view(B,j,:)))) for j in axes(U,2))
end
"Nonoverlapping equal-length windows, without replacement; no silent count reduction."
function window_starts(rng,T,L,N)
    T>=N*L && L>=1 && N>=1 || throw(ArgumentError("Insufficient nonoverlapping reference windows"))
    remainder=T-N*L;phase=rand(rng,0:min(L-1,remainder))
    grid=collect(1+phase:L:T-L+1)
    length(grid)>=N || error("Reference grid cannot supply requested member count")
    grid[randperm(rng,length(grid))[1:N]]
end
function eligible_lags(base,T,fractions,minpairs)
    candidates=sort(unique(max(1,round(Int,base*f)) for f in fractions))
    [(lag=l,eligible=T-l>=minpairs) for l in candidates]
end
phasebin(x,bins)=mod(floor(Int,mod(x,2pi)/(2pi)*bins),bins)+1
function times(T,lag,q)
    lag>=0 && T-lag>=q && q>=1 || throw(ArgumentError("Insufficient within-segment pairs"))
    unique(round.(Int,range(1,T-lag;length=q)))
end
"A is standardized D x time x member. No pair can cross a member/segment boundary."
function sampled_features(A::AbstractArray{<:Real,3},lag::Int,q::Int;members=collect(axes(A,3)),first_index=1,phase_step=0.)
    D,T,N=size(A);all(j->1<=j<=N,members) || throw(BoundsError(A,members))
    isempty(members) && throw(ArgumentError("Empty member subset"))
    idx=times(T,lag,q);n=length(members)*length(idx)
    X=Matrix{Float64}(undef,lag==0 ? D : 2D,n)
    phases=phase_step==0 ? nothing : Matrix{Float64}(undef,length(idx),length(members))
    column=0
    for (j,member) in enumerate(members),(i,t) in enumerate(idx)
        column+=1;X[1:D,column].=view(A,:,t,member)
        lag>0 && (X[D+1:2D,column].=view(A,:,t+lag,member))
        phases===nothing || (phases[i,j]=(first_index+t-1)*phase_step)
    end
    (;X,phases,n_members=length(members),n_times=length(idx),lag)
end
"Reference sampled inside each nonoverlapping window; Duffing matches start-phase bins."
function reference_features(pool::AbstractMatrix,starts,T,lag,q;rng=MersenneTwister(0),
        phases=nothing,phase_step=0.,first_index=1,bins=24,shuffle=false)
    D,P=size(pool);idx=times(T,lag,q);N=length(starts)
    all(s->s>=1 && s+T-1<=P,starts) || throw(BoundsError(pool,starts))
    phases===nothing || size(phases)==(length(idx),N) || throw(DimensionMismatch("Phase queries"))
    X=Matrix{Float64}(undef,lag==0 ? D : 2D,N*length(idx));column=0
    for (j,s) in enumerate(starts)
        perm=shuffle ? phase_shuffle(T,rng;phase_step,first_index=first_index+s-1,bins) : collect(1:T)
        groups=phases===nothing ? nothing : [Int[] for _ in 1:bins]
        if groups!==nothing
            for t in 1:T-lag
                push!(groups[phasebin((first_index+s+t-2)*phase_step,bins)],t)
            end
        end
        used=Set{Int}()
        for (i,nominal) in enumerate(idx)
            t=nominal
            if groups!==nothing
                possible=filter(v->!(v in used),groups[phasebin(phases[i,j],bins)])
                isempty(possible) && throw(ArgumentError("Reference cannot match forcing-phase bin without reuse"))
                t=rand(rng,possible);push!(used,t)
            end
            column+=1;X[1:D,column].=view(pool,:,s+perm[t]-1)
            lag>0 && (X[D+1:2D,column].=view(pool,:,s+perm[t+lag]-1))
        end
    end
    X
end
"Shuffle within one window; Duffing permutes within phase bins, preserving phase membership."
function phase_shuffle(T,rng;phase_step=0.,first_index=1,bins=24)
    groups=phase_step==0 ? [collect(1:T)] : [findall(t->phasebin((first_index+t-1)*phase_step,bins)==b,1:T) for b in 1:bins]
    perm=collect(1:T)
    for g in groups;perm[g].=shuffle(rng,g);end
    perm
end
end
