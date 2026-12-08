"""Recompute Appendix F's finite-ensemble counterexample, using only the standard library."""
def crps(x,y):
 n=len(x);return sum(abs(z-y) for z in x)/n-sum(abs(a-b) for a in x for b in x)/(2*n*n)
x=(0.,0.,3.);corrected=(0.,0.,0.);truth=1.
assert abs(crps(x,truth)-2/3)<1e-14 and crps(corrected,truth)==1
assert sum(abs(z-truth) for z in x)/3==4/3
print('Original: CRPS=2/3, W1=4/3; corrected: CRPS=1, W1=1')
