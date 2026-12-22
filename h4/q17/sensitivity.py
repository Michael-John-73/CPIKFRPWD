"""I refit the calibration rules on photographer-resampled score vectors."""
import itertools

import numpy as np
from scipy.optimize import isotonic_regression
from scipy.special import betaincc
from q17 import require


def predictors(z, events, tau, dimension):
    n,k = z.shape
    scale = np.mean(z ** 4, axis=0)**.25
    h = scale**1.2
    counts = events.sum(0)
    require(np.array_equal(z > 1., events), "Ratio mismatch")
    e = counts/n
    g = (counts.sum()-counts)/(n*(k-1))
    # Eq. 13. Compute the all-donor survival by key, remove the target key.
    above = np.zeros(k, np.int64)
    for i, values in enumerate(np.sort(z.T, axis=1)):
        add = n - np.searchsorted(values, (scale[i]/scale)**1.2, side="right")
        add[i] = 0
        above += add
    tail = above/(n*(k-1))
    s0 = (3/(dimension*(dimension+2)))**.25/tau
    spherical = betaincc(.5,(dimension-1.)/2, np.minimum(1.,tau * (s0/scale)**1.2)**2)
    order = np.argsort(scale)
    require(np.all(np.diff(scale[order])>0), "Tied key scales need tied-block regression")
    monotone = np.empty(k)
    for i in range(k):
        donor = order[order!=i]
        monotone[i] = np.interp(scale[i],scale[donor],isotonic_regression(e[donor]).x)
    return dict(e=e,g=g,S=spherical,T=tail,M=monotone,Tshift=np.roll(tail,1))


def solve(a, b, energy):
    # Minimize w'Aw - 2 b'w on each non-empty face of the simplex.
    m,p = b.shape
    candidates = []
    for size in range(1,p+1):
        for face in itertools.combinations(range(p),size):
            w = np.zeros_like(b)
            if size==1:
                w[:,face[0]] = 1.
            else:
                # Difference basis e_i - e_anchor.
                v = np.eye(p)[:,face[:-1]] - np.eye(p)[:,[face[-1]]]
                h = v.T @ a @ v
                rhs = (b - a[:,:,face[-1]]) @ v
                coef = np.linalg.solve(h,rhs[...,None])[...,0]
                w[:,face[:-1]]=coef
                w[:,face[-1]]=1.-coef.sum(-1)
            candidates.append(w)
    weights = np.stack(candidates,axis=1)
    value = ((weights @ a - 2*b[:,None,:])*weights).sum(-1) + energy[:,None]
    value[weights.min(-1)< -1e-12] = np.inf
    minimum = value.min(axis=1)
    selected = np.where(value <= (minimum*(1.+1e-13)+energy*1e-26)[:,None],
                        (weights**2).sum(axis=-1), np.inf).argmin(axis=1)
    w = np.maximum(weights[np.arange(m),selected],0.)
    w /= w.sum(-1,keepdims=True)
    g = (a @ w[...,None])[...,0]-b
    gap = ((g*w).sum(-1)-g.min(-1)).max()
    require(gap<1e-15, f"Simplex gap {gap}")
    return w, gap


def refit(u, cfg, *, index=None):
    ids, folds = u["authors"], u["folds"]
    rows = np.arange(len(ids))
    if index is not None:
        rng = np.random.default_rng(np.random.SeedSequence([cfg["refit_seed"],index,111]))
        pool = [np.unique(ids[folds==f]) for f in range(5)]
        authors = np.concatenate([rng.choice(a,len(a),replace=True) for a in pool])
        sampled = [np.flatnonzero(ids==a) for a in authors]
        rows = np.concatenate(sampled)
        ids = np.repeat(np.arange(len(authors)),[len(rows_) for rows_ in sampled])
    z, ev, f = u["z"][rows], u["events"][rows], folds[rows]
    n,k = z.shape
    full = predictors(z,ev,float(u["tau"]),int(u["dimension"]))
    train = [predictors(z[f!=i],ev[f!=i],float(u["tau"]),int(u["dimension"])) for i in range(5)]
    freq = np.stack([ev[f==i].mean(0) for i in range(5)])
    omega = np.bincount(f)/(n*k)
    p = u["priors"].reshape(-1,k)
    r = np.zeros((len(np.unique(ids)),k))
    np.add.at(r, ids, ev)
    r -= np.bincount(ids)[:,None] * full["e"]
    gram = r.T @ r
    iso = np.eye(k)*np.trace(gram)/k
    lam = cfg["lambda"] / (n * cfg["alpha"]**2) * (2/k)**2
    result = []
    gaps = []
    for rule in cfg["rules"]:
        fields = ["e","g"] + ([] if rule=="B" else [rule if rule=="Tshift" else rule[0]])
        def design(d):
            return np.stack([p]+[np.broadcast_to(d[key],p.shape) for key in fields],axis=2)
        xf = design(full)
        a = np.zeros((len(p),xf.shape[2],xf.shape[2]))
        b = np.zeros((len(p),xf.shape[2]))
        energy = np.full(len(p),np.sum(omega*(freq**2).sum(axis=1)))
        for j,fold in enumerate(train):
            x = design(fold)
            a += omega[j] * (x.swapaxes(-1,-2) @ x)
            b += omega[j] * (x.swapaxes(-1,-2) @ freq[j])
        if rule in ("S1","M1","T1","Tiso","Tshift"):
            penalty = lam * (iso if rule=="Tiso" else gram)
            xt = xf.swapaxes(-1,-2) @ penalty
            a += xt @ xf
            b += (xt @ result[0][...,None])[...,0]
            energy += ((result[0] @ penalty)*result[0]).sum(1)
        w,gap=solve(a,b,energy)
        gaps.append(gap)
        result.append((xf*w[:,None,:]).sum(axis=2))
    return np.stack(result).reshape(len(result),*u["priors"].shape), max(gaps)
