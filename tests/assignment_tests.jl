using Test
@testset "Random donor contract" begin
    scores=collect(1.:20.);finite=trues(20);finite[1]=false
    bad=[2,4,6,8]
    d=pd_donors(bad,finite,"random";seed=2026121401,event=3)
    @test d==pd_donors(reverse(bad),finite,"random";seed=2026121401,event=3)
    @test Set(keys(d))==Set(bad)
    @test all(v->finite[v] && !(v in bad),values(d))
    @test_throws ErrorException pd_donors(bad,finite,"cyclic";seed=1,event=1)
    @test pd_donors(Int[],finite,"random";seed=1,event=1)==Dict{Int,Int}()
    @test_throws V4NumericalForecastError pd_donors([1,2],falses(2),"random";seed=1,event=1)
    # With replacement must permit multiple recipients to share the sole eligible donor.
    @test collect(values(pd_donors([1,2,3],trues(4),"random";seed=1,event=1)))==[4,4,4]
    random_bad=pd_recipients(scores,finite,5,"random";seed=8,event=2)
    @test length(unique(random_bad))==5
    @test random_bad==pd_recipients(scores,finite,5,"random";seed=8,event=2)
    @test pd_rng(7,1,1)!=pd_rng(7,1,2)
    X=reshape(collect(1.:200.),2,100)
    start,Y=pd_training_window(X,10,7,1,1)
    @test size(Y)==(2,11)
    @test Y==X[:,start:start+10]
    @test_throws ErrorException pd_training_window(X,100,7,1,1)
end
