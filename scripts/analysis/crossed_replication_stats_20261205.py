"""Finite crossed-design bootstrap: resample factor levels, never the six cells as iid."""
import itertools,math,statistics

def quantile(values,p):
 v=sorted(values);x=(len(v)-1)*p;i=int(x);return v[i]+(v[min(i+1,len(v)-1)]-v[i])*(x-i)
def crossed_means(matrix):
 nb=len(matrix);np=len(matrix[0]);assert nb>=2 and np>=2 and all(len(r)==np for r in matrix)
 assert all(math.isfinite(x) for r in matrix for x in r)
 return [statistics.mean(matrix[i][j] for i in ii for j in jj)
         for ii in itertools.product(range(nb),repeat=nb)
         for jj in itertools.product(range(np),repeat=np)]
def summarize(matrix):
 values=[x for r in matrix for x in r];nfinite=sum(math.isfinite(x) for x in values)
 if nfinite!=len(values):return dict(mean=math.nan,minimum=math.nan,maximum=math.nan,bootstrap_low=math.nan,bootstrap_high=math.nan,n_finite=nfinite,n_conditions=len(values),n_improved=sum(x<0 for x in values if math.isfinite(x)))
 boot=crossed_means(matrix)
 return dict(mean=statistics.mean(values),minimum=min(values),maximum=max(values),bootstrap_low=quantile(boot,.025),bootstrap_high=quantile(boot,.975),n_finite=nfinite,n_conditions=len(values),n_improved=sum(x<0 for x in values))
