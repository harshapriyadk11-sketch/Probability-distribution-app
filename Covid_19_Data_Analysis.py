import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
 
rng = np.random.default_rng(42)
# Synthetic daily tests; no actual patient or surveillance data.
day = np.arange(1, 61)
tests = 200
rate = np.r_[np.full(20,.055), np.linspace(.055,.025,20),
             np.full(20,.025)]
positive = rng.binomial(tests, rate)
early, late = positive[:20], positive[-20:]
n = tests*20
k1, k2 = early.sum(), late.sum()
p1, p2 = k1/n, k2/n
# Beta(1,1) prior, binomial likelihood for early period.
a, b = 1+k1, 1+n-k1
lo, hi = stats.beta.ppf([.025,.975],a,b)
print(f'Early positives={k1}/{n}, rate={p1:.4f}')
print(f'Late positives={k2}/{n}, rate={p2:.4f}')
print(f'Posterior Beta({a},{b}); mean={a/(a+b):.4f}')
print(f'95% credible interval=({lo:.4f},{hi:.4f})')
# Two-sided two-proportion Z test using pooled estimate.
pooled = (k1+k2)/(2*n)
se = np.sqrt(pooled*(1-pooled)*(2/n))
z = (p1-p2)/se
p = 2*stats.norm.sf(abs(z))
print(f'Z={z:.4f}, p={p:.4g}')
# Poisson approximation to daily positives in stable early period.
lam = early.mean()
print(f'Poisson lambda={lam:.3f} positives/day')
print(f'Observed sample variance={early.var(ddof=1):.3f}')
reg = stats.linregress(day,positive)
print(f'Positives={reg.intercept:.4f}+{reg.slope:.4f}*day')
print(f'Trend R2={reg.rvalue**2:.4f}, p={reg.pvalue:.4g}')
fig, ax = plt.subplots(1,2,figsize=(8,3.4))
grid = np.arange(0,early.max()+3)
freq = np.bincount(early,minlength=len(grid))/len(early)
ax[0].bar(grid,freq,alpha=.55,label='Observed')
ax[0].plot(grid,stats.poisson.pmf(grid,lam),'o-',
           label='Poisson fit')
ax[0].set(xlabel='Daily positives',ylabel='Probability',
          title='Early-period counts'); ax[0].legend()
ax[1].plot(day,positive,marker='.',label='Simulated counts')
ax[1].plot(day,reg.intercept+reg.slope*day,label='Linear trend')
ax[1].set(xlabel='Day',ylabel='Positive tests (of 200)',
          title='Synthetic time series')
ax[1].legend(); fig.tight_layout(); plt.show()
