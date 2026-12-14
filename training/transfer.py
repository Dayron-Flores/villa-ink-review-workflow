"""Lightweight ink transfer. Uses no torch, no pickled models and no network."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy import ndimage as nd
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

HALO = 40
ALL = ("raw", "beta", "isotonic", "spatial", "ct", "fusion", "uniform", "active", "edge")


def array(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def check(score, ct):
    if score is not None and (score.dtype != np.uint8 or score.ndim != 2):
        raise ValueError("Expected a uint8 Reader H x W score raster")
    if ct is not None and (ct.dtype != np.uint8 or ct.ndim != 3 or ct.shape[0] != 24):
        raise ValueError("Expected a uint8 24 x H x W pooled stack")
    if score is not None and ct is not None and score.shape != ct.shape[1:]:
        raise ValueError("Unregistered extents")
    if score is None and ct is None:
        raise ValueError("Supply the required score map and/or stack")


def features(score, ct):
    """Finite-support features allow a row block to match whole-frame application."""
    check(score, ct)
    x = {}
    if score is not None:
        p = (score.astype(np.float32) + 0.5) / 256
        x.update(logp=np.log(p), logq=-np.log1p(-p))
        for r in (3, 12, HALO):
            a = nd.uniform_filter(p, 2*r+1)
            x[f"contrast{r}"] = p - a
            x[f"spread{r}"] = np.sqrt(np.maximum(nd.uniform_filter(p*p, 2*r+1) - a*a, 0))
    if ct is not None:
        # Fixed bands and within-plane contrast at two scales. No annotations at inference.
        for k in range(0, 24, 4):
            a = ct[k:k+4].mean(0, dtype=np.float32) / 255
            x[f"level{k}"] = a
            x[f"local{k}"] = a - nd.uniform_filter(a, 21)
            x[f"grain{k}"] = nd.uniform_filter(np.abs(a-nd.uniform_filter(a, 5)), 11)
    return x


def logistic(x, keys, y, indices, weight=None):
    """Damped, regularized logistic regression. Fold normalization into the exported model."""
    z = np.stack([x[k].ravel()[indices] for k in keys], 1).astype(np.float64)
    if np.unique(y).size != 2:
        raise ValueError("Need examples of both classes")
    mu, sd = z.mean(0), np.maximum(z.std(0), 1e-5)
    z = np.column_stack((np.ones(len(z)), (z-mu)/sd))
    w = np.ones(len(z)) if weight is None else np.asarray(weight, float)
    w = w / w.sum()
    reg = np.eye(z.shape[1]) * 0.002
    reg[0, 0] = 0
    b = np.zeros(z.shape[1])
    for _ in range(16):
        p = expit(z @ b)
        grad = z.T @ (w * (p-y)) + reg @ b
        hessian = z.T @ ((w*p*(1-p))[:, None]*z) + reg
        update = np.linalg.solve(hessian, grad)
        b -= update
        if np.max(abs(update)) < 1e-7:
            break
    coef = b[1:] / sd
    return {"offset":float(b[0]-coef@mu), "coefficients":dict(zip(keys, coef.tolist()))}


def forward(model, x, score, idx=None):
    def take(a):
        return a if idx is None else a.ravel()[idx]
    if "table" in model:
        return np.asarray(model["table"],np.float32)[take(score)]
    z = np.zeros_like(take(x[next(iter(model["coefficients"]))]), np.float32)
    z.fill(model["offset"])
    for k, c in model["coefficients"].items():
        z += c * take(x[k])
    return expit(z)


def fit(score, ct, ink, supervised, valid, seed=306):
    check(score,ct)
    if any(v.shape != score.shape for v in (ink,supervised,valid)):
        raise ValueError("Mismatched mask dimensions")
    rng = np.random.default_rng(seed)
    zone = supervised & ~nd.maximum_filter(valid, size=129)
    pool = np.flatnonzero(zone)
    val = np.flatnonzero(supervised & valid)
    if len(pool) < 16384 or np.unique(ink.ravel()[val]).size != 2:
        raise ValueError("Expected at least 16384 training locations and two validation classes")
    high = rng.permutation(pool)[:min(98304,len(pool))]
    labels = ink.ravel()
    x = features(score,ct)
    beta = ["logp","logq"]
    ct_keys = [k for k in x if k.startswith(("level","local","grain"))]
    spatial = [k for k in x if k not in ct_keys]
    z = np.arange(256)
    out = {"raw":{"table":(z/255).tolist()}}
    curve = IsotonicRegression(out_of_bounds="clip").fit(score.ravel()[high], labels[high])
    out["isotonic"] = {"table":curve.predict(z).tolist()}
    for name, keys in [("beta",beta),("spatial",spatial),("ct",ct_keys),("fusion",list(x))]:
        out[name] = logistic(x,keys,labels[high],high)
    # Convert the pointwise beta response to a single byte-indexed float table.
    table = forward(out["beta"],features(z.astype("u1")[None,:],None),z[None,:])[0]
    out["beta"] = {"table":table.tolist()}
    # A two-batch label acquisition simulation. The second sample only uses the first fit.
    one = high[:8192]
    base = logistic(x, list(x), labels[one], one)
    query = high[8192:]
    uncertain = np.abs(forward(base, x, score, query) - 0.5)
    trial = np.r_[one,query[np.argsort(uncertain,kind="stable")[:8192]]]
    for name,idx in [("uniform",high[:16384]),("active",trial)]:
        out[name] = logistic(x,list(x),labels[idx],idx)
    # Use only chosen training-zone labels for boundary detection. Never read a validation label.
    band = nd.maximum_filter(ink & zone, size=7) & nd.maximum_filter(~ink & zone, size=7)
    out["edge"] = logistic(x,list(x),labels[high],high,1+2*band.ravel()[high])
    y = labels[val].astype(np.float64)
    preds = {k:forward(out[k],x,score,val).astype(np.float64) for k in ALL}
    stats = {k:{"brier":float(np.mean((v-y)**2)), "ap":float(average_precision_score(y,v))}
             for k,v in preds.items()}
    shortlist = [k for k in ALL if stats[k]["ap"] >= stats["raw"]["ap"]-0.005]
    best = min(shortlist,key=lambda k:stats[k]["brier"])
    # Repetitions are allowed. Each new component reduces the next average's source loss.
    weights = {}
    running = np.zeros_like(y)
    for n in range(1,21):
        pick = min(ALL,key=lambda k:np.mean(((running+preds[k])/n-y)**2))
        weights[pick] = weights.get(pick,0)+1
        running += preds[pick]
    return dict(models=out,chosen=best,mixture={k:v/20 for k,v in weights.items()},
                validation=stats,train_budget=len(high),pool=len(pool),val=len(val),
                query_ink=int(labels[trial].sum()),uniform_ink=int(labels[high[:16384]].sum()),
                edge_samples=int(band.ravel()[high].sum()),seed=seed)


def predict(model, score, ct, names, block, sink):
    check(score,ct)
    if block < 1:
        raise ValueError("Rows per block must be positive")
    height = score.shape[0] if score is not None else ct.shape[1]
    combine = {n:(model["mixture"] if n=="mix" else {model["chosen"] if n=="selected" else n:1.0}) for n in names}
    required = sorted(set(k for d in combine.values() for k in d))
    need_stack = any(k not in ("raw","beta","isotonic","spatial") for k in required)
    need_map = any(k!="ct" for k in required)
    if (need_stack and ct is None) or (need_map and score is None):
        raise ValueError("Missing inputs for requested model")
    for start in range(0,height,block):
        stop = min(start+block,height)
        lo,hi = max(start-HALO,0),min(stop+HALO,height)
        a = score[lo:hi] if need_map else None
        b = ct[:,lo:hi] if need_stack else None
        x = features(a,b) if any("table" not in model["models"][k] for k in required) else {}
        maps = {k:forward(model["models"][k],x,a)[start-lo:stop-lo] for k in required}
        for name, weights in combine.items():
            sink[name][start:stop] = sum(w*maps[k] for k,w in weights.items())


def source(inputs, score):
    def read(name):
        return array(inputs/(name+".npy"))
    return fit(score,read("pooled"),read("inklabels")>0,read("supervision")>0,read("validation")>0)


def match_histogram(score, rank):
    """Reorder the original bytes by a new ranking. Requires one complete crop."""
    if score.shape != rank.shape or score.dtype != np.uint8 or not np.isfinite(rank).all():
        raise ValueError("Invalid reference or rank raster")
    index = np.argsort(rank.ravel(),kind="stable")
    image = np.empty(score.size,dtype=np.uint8)
    image[index] = np.repeat(np.arange(256,dtype=np.uint8),np.bincount(score.ravel(),minlength=256))
    return image.reshape(score.shape)


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action",required=True)
    f = commands.add_parser("fit")
    f.add_argument("source",type=Path)
    f.add_argument("score",type=Path)
    f.add_argument("model",type=Path)
    q = commands.add_parser("predict")
    q.add_argument("model",type=Path)
    q.add_argument("output",type=Path)
    q.add_argument("--score",type=Path)
    q.add_argument("--ct",type=Path)
    q.add_argument("--head",choices=ALL+("selected","mix"),default="selected")
    q.add_argument("--keep-histogram",action="store_true",help="Re-rank the original scores, one complete raster must fit in memory")
    q.add_argument("--rows",type=int,default=128)
    a = p.parse_args()
    if a.action=="fit":
        payload=source(a.source,array(a.score))
        with a.model.open("x") as f:
            json.dump(payload,f,indent=2,allow_nan=False)
        return
    m=json.loads(a.model.read_text())
    score,ct=(array(v) if v else None for v in (a.score,a.ct))
    check(score,ct)
    shape=score.shape if score is not None else ct.shape[1:]
    if a.output.exists():
        raise FileExistsError(a.output)
    if a.rows<1:raise ValueError("Invalid row block")
    import tempfile
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        path=Path(tmp)/"prob.npy"
        dest=np.lib.format.open_memmap(path,mode="w+",shape=shape,dtype="float32")
        predict(m,score,ct,[a.head],a.rows,{a.head:dest})
        if a.keep_histogram:
            if score is None:
                raise ValueError("Supply the raw map to preserve its histogram")
            dest[:] = match_histogram(score,dest).astype(np.float32)/255
        dest.flush()
        del dest
        path.rename(a.output)


if __name__=="__main__":
    cli()
