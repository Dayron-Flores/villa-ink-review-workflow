"""Score calibration, restricted ranking and training operations for registered arrays."""
import numpy as np
from scipy import ndimage as nd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from locked import table
from transfer import predict, match_histogram


def byte(a):
    if a.dtype!=np.uint8 or not a.size or a.ndim!=2:
        raise ValueError("Require a nonempty uint8 matrix")


def mask(a, shape):
    if a.shape!=shape or a.dtype!=bool:
        raise ValueError("Supply a registered boolean mask")
    return a


def counts(score,ink,valid):
    """T02. Each shard returns two count vectors. Add vectors before fitting."""
    byte(score)
    valid=mask(valid,score.shape)
    pos=mask(ink,score.shape)&valid
    return np.array([np.bincount(score[valid],minlength=256),
                     np.bincount(score[pos],minlength=256)],dtype=np.int64)


def curves(stats):
    c=np.asarray(stats)
    if c.shape!=(2,256) or c.dtype.kind not in "iu" or (c<0).any() or (c[1]>c[0]).any():
        raise ValueError("Invalid byte counts")
    n,k=c
    use=n>0
    if not 0<k.sum()<n.sum() or use.sum()<2:
        raise ValueError("Need both classes and distinct scores")
    z=np.arange(256)
    iso=IsotonicRegression(out_of_bounds="clip").fit(z[use],k[use]/n[use],sample_weight=n[use])
    # Equivalent byte sufficient statistics for a positive temperature baseline.
    l=logit((z+0.5)/256)
    def loss(a):
        p=expit(l*a)
        return float(np.sum(k*(1-p)**2+(n-k)*p**2)/n.sum())
    r=minimize_scalar(loss,bounds=(0.25,4),method="bounded")
    if not r.success:raise RuntimeError("Temperature fit failed")
    return iso.predict(z),expit(l*r.x).astype("f4")


def choose(candidates,stats):
    """T08. Require strict float32 order and unchanged decisions for every possible byte."""
    z=np.arange(256)
    n,k=stats
    if not (0<k.sum()<n.sum()):raise ValueError("Need both validation classes")
    curves={"raw":(z/255).astype("f4")}
    for name,p in candidates.items():
        if name=="raw":raise ValueError("Reserved name")
        curves[name]=np.asarray(p,dtype="f4")
    errors={}
    rejected=[]
    for name,p in curves.items():
        if p.shape!=(256,) or not np.isfinite(p).all() or p.min()<0 or p.max()>1:
            raise ValueError("Malformed probability table")
        if (np.diff(p)<=0).any() or np.any((p>=.5)!=(z>=128)):
            rejected.append(name)
            continue
        p=p.astype(float)
        errors[name]=float((k*(1-p)**2+(n-k)*p**2).sum()/n.sum())
    best=min(errors,key=errors.get)
    return dict(selected=best,rejected=rejected,validation_brier=errors,
                table=curves[best].tolist())


def reorder(score,rank,editable):
    """T04. Histogram transport restricted to a caller-specified region."""
    byte(score)
    editable=mask(editable,score.shape)
    if rank.shape!=score.shape or not np.isfinite(rank[editable]).all():
        raise ValueError("Invalid rank inside editable region")
    out=score.copy()
    if editable.any():out[editable]=match_histogram(score[editable],rank[editable])
    return out


def fuse_valid(model,score,ct,observed,rows=128):
    """T05. Reject incomplete context of the exact 24-plane fusion in transfer.py."""
    byte(score)
    observed=mask(observed,ct.shape)
    if not np.isfinite(ct).all() or ct.shape!=(24,*score.shape) or ct.dtype!=np.uint8:
        raise ValueError("Expected 24 registered byte planes")
    # level has radius 0, local 10, grain 2+5. Reader score inputs are held fixed.
    unsafe=nd.maximum_filter(~observed.all(0),size=21,mode="reflect")
    dest={"fusion":np.empty(score.shape,"f4")}
    predict(model,score,np.where(observed,ct,0).astype("u1"),["fusion"],rows,dest)
    out=dest["fusion"]
    out[unsafe]=np.nan
    return out


def strata(score,eligible):
    """T06. Build the sampling frame without labels."""
    byte(score)
    idx=np.flatnonzero(mask(eligible,score.shape))
    if not len(idx):raise ValueError("Empty frame")
    group=score.ravel()[idx]//32
    return [idx[group==g] for g in np.unique(group)]


def draw(groups,budget,seed):
    """Proportional allocation with one observation minimum in each nonempty group."""
    counts=np.array([len(g) for g in groups])
    if not len(groups)<=budget<=counts.sum() or (counts<=0).any():
        raise ValueError("Budget outside frame or cannot sample each stratum")
    rng=np.random.default_rng(seed)
    q=(budget-len(groups))*(counts-1)/max(1,int((counts-1).sum()))
    alloc=1+np.floor(q).astype(int)
    extra=budget-int(alloc.sum())
    order=np.argsort(-(q%1),kind="stable")
    alloc[order[:extra]]+=1
    picks=[rng.choice(g,size=n,replace=False) for g,n in zip(groups,alloc)]
    w=np.repeat(counts/(counts.sum()*alloc),alloc)
    return np.concatenate(picks),w


def edge(ink,valid):
    """Edge supervision requires observed labels of both classes inside the window."""
    valid=mask(valid,ink.shape)
    return valid & nd.maximum_filter(ink&valid,7) & nd.maximum_filter((~ink)&valid,7)


def edge_weights(ink,valid,box,halo=3):
    """T07. Reference labels can be arrays on disk. A three-pixel halo is sufficient."""
    y,x,h,w=box
    if ink.shape!=valid.shape or ink.dtype!=bool or valid.dtype!=bool or ink.ndim!=2:
        raise ValueError("Expected two registered boolean arrays")
    if min(y,x,halo)<0 or min(h,w)<1 or y+h>ink.shape[0] or x+w>ink.shape[1]:
        raise ValueError("Crop outside the image")
    a,b=max(0,y-halo),max(0,x-halo)
    r=np.s_[a:y+h+halo,b:x+w+halo]
    weights=valid[r].astype("u1")+2*edge(ink[r],valid[r])
    return weights[y-a:y-a+h,x-b:x-b+w]



def rim(shape,width=64):
    if width<1 or 2*width>=min(shape):
        raise ValueError("Invalid edge width")
    m=np.ones(shape,bool)
    m[width:-width,width:-width]=False
    return m


def protect_center(original,padded,width=64):
    """T03. Preserve all original bytes away from boundaries."""
    byte(original)
    byte(padded)
    if padded.shape!=original.shape:raise ValueError("Unregistered images")
    return np.where(rim(original.shape,width),padded,original)


def ensemble(original,transposed_back):
    """T09. Average a registered pair exactly, after restoring the native orientation."""
    byte(original)
    byte(transposed_back)
    if original.shape!=transposed_back.shape:raise ValueError("Unregistered pair")
    return (original.astype("f4")+transposed_back)/510
