"""I calculate paired evaluation and calibration contrasts for H4."""
import numpy as np
from q17 import require


def contrasts(cfg: dict, name: str, q: np.ndarray, y: np.ndarray, authors: np.ndarray, refits: np.ndarray,
              pairs: list[tuple[int,int]]) -> tuple[list[dict],np.ndarray,np.ndarray]:
    i,j = (np.asarray(v) for v in zip(*pairs))
    _,group = np.unique(authors,return_inverse=True)
    n,k = y.shape
    sizes = np.bincount(group)
    g = len(sizes)
    totals = np.zeros((g,k),dtype=np.float64)
    np.add.at(totals,group,y)
    require(np.array_equal(totals.sum(0),y.sum(0)), "Author totals do not match")
    p = y.mean(axis=0)
    errors = q-p
    keyloss = (errors**2).mean(axis=2)
    mse = keyloss.mean(axis=-1)
    level = (errors.mean(axis=-1)**2).mean(axis=-1)
    delta = mse[i]-mse[j]
    # The p^2 term cancels, so author groups can be drawn once for all contrasts.
    slope = (2/k)*(q[j]-q[i]).mean(axis=2)
    offset = (q[i]**2-q[j]**2).mean(axis=(2,3))
    def fixed(rates):
        return offset+(rates@slope.reshape(-1,k).T).reshape(-1,*offset.shape)
    np.testing.assert_allclose(delta,fixed(p)[0],atol=3e-19,rtol=1e-10)
    omit = fixed((totals.sum(0)-totals)/(n-sizes[:,None]))
    rng = np.random.default_rng(cfg["eval_seeds"][name])
    draws = []
    for start in range(0,cfg["author_resamples"],64):
        m = rng.multinomial(g, np.full(g,1/g),size=min(64,cfg["author_resamples"]-start)).astype(float)
        draws.append(fixed((m@totals)/(m@sizes)[:,None]))
    eval_draws = np.concatenate(draws)
    eval_bounds = np.quantile(eval_draws, cfg["percentiles"], axis=0)
    new_loss = np.array([((refit-p)**2).mean(axis=(2,3)) for refit in refits])
    cal_draws = new_loss[:,i]-new_loss[:,j]
    cal_bounds = np.quantile(cal_draws, cfg["percentiles"], axis=0)
    rows = []
    for a,(left,right) in enumerate(pairs):
        for b,model in enumerate(cfg["priors"]):
            keys = keyloss[left,b]-keyloss[right,b]
            mean_gain = level[left,b]-level[right,b]
            dropkey = (delta[a,b]*k-keys)/(k-1)
            rows.append(dict(view=name,model=model,contrast=cfg["differences"][a],
                       left_mse=mse[left,b],right_mse=mse[right,b],delta=delta[a,b],keys_better_right=int((keys>0).sum()),
                       level=mean_gain,centered=delta[a,b]-mean_gain,
                       eval_p025=eval_bounds[0,a,b],eval_p975=eval_bounds[1,a,b],
                       cal_p025=cal_bounds[0,a,b],cal_p975=cal_bounds[1,a,b],
                       min_drop_key=dropkey.min(),max_drop_key=dropkey.max(),
                       min_drop_author=omit[:,a,b].min(),max_drop_author=omit[:,a,b].max()))
    return rows,eval_draws,cal_draws
