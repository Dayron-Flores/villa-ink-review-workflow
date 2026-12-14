import numpy as np
import pytest
from extensions import (counts,curves,choose,reorder,edge_weights,draw,strata,protect_center,
                       ensemble, fuse_valid)
from incremental import render,key
from views import canvas,align


def test_non_square_orientation():
    a=np.random.default_rng(42).integers(256,size=(24,384,394),dtype="u1")
    assert np.array_equal(a[6],align(canvas(a,True,96)[6],True,96))
    assert np.array_equal(ensemble(a[0],a[1]),ensemble(a[1].T,a[0].T).T)


def test_histogram_shards():
    from sklearn.isotonic import IsotonicRegression
    z=np.arange(256)
    x=np.arange(8192,dtype="u1").reshape(128,64)
    ink=x>110
    ink[::4]=~ink[::4]
    valid=x!=42
    first=counts(x[:45],ink[:45],valid[:45])
    last=counts(x[45:],ink[45:],valid[45:])
    model=IsotonicRegression(out_of_bounds="clip").fit(x[valid],ink[valid])
    np.testing.assert_allclose(curves(first+last)[0],model.predict(z),rtol=0,atol=1e-14)
    other=ink.copy()
    other[~valid]=~other[~valid]
    assert np.array_equal(counts(x,other,valid),first+last)


def test_degenerate_shard():
    with pytest.raises(ValueError):curves(np.zeros((2,256),int))


def test_unseen_cutoff():
    x=np.array([[0,255]],dtype="u1")
    stats=counts(x,x>128,x>=0)
    z=np.arange(256)/255
    bad=z.copy()
    bad[128]=.499
    result=choose({"flips":bad,"ties":np.round(z)},stats)
    assert result["selected"]=="raw"
    assert result["rejected"]==["flips","ties"]


def test_locked_area():
    x=np.arange(256,dtype="u1").reshape(16,16)
    rank=255-x
    mask=x>33
    y=reorder(x,rank,mask)
    assert np.array_equal(x[~mask],y[~mask])
    assert np.array_equal(x[mask],y[mask][::-1])
    assert np.array_equal(reorder(x,rank,x>255),x)
    np.testing.assert_array_equal(protect_center(x,rank,2)[2:-2,2:-2],x[2:-2,2:-2])


def test_small_groups():
    x=np.zeros((17,23),dtype="u1")
    x[1,2]=255
    groups=strata(x,x<256)
    idx,w=draw(groups,10,7)
    assert len(set(idx))==10 and np.isclose(w.sum(),1)
    assert np.isclose((x.ravel()[idx]>0)@w,1/x.size)
    with pytest.raises(ValueError):draw(groups,1,7)


def test_loss_edge():
    x=np.zeros((32,29),bool)
    x[:,15:]=1
    m=np.ones_like(x)
    w=edge_weights(x,m,(0,0,9,15))
    assert (w[:,-3:]==3).all() and (w[:,:-3]==1).all()
    m[x]=False
    assert (edge_weights(x,m,(0,0,32,29))==m).all()
    with pytest.raises(ValueError):edge_weights(x,m,(0,15,32,15))


def test_hole_expands():
    a=np.zeros((24,35,40),dtype="u1")
    valid=np.ones_like(a,dtype=bool)
    valid[0,12,16]=False
    model={"models":{"fusion":{"coefficients":{"local0":1},"offset":0}}}
    out=fuse_valid(model,a[0],a,valid,rows=12)
    assert np.isnan(out[2:23,6:27]).all() and np.isnan(out).sum()==441
    assert (out[np.isfinite(out)]==.5).all()


def test_patch_cache(tmp_path):
    a=np.random.default_rng(17).integers(0,256,(24,1024,1024),dtype="u1")
    def fn(p):return p[8].astype("f4")/255
    cache=tmp_path/"cache"
    run=lambda v,tag,sig:render(v,fn,sig,cache,tmp_path/tag)[1]
    assert run(a,"first","a")["hits"]==0
    a[0]=0
    assert run(a,"excluded","a")["hits"]==9
    a[12,338,326]^=255
    assert run(a,"seam","a")["inferred"]==4
    assert run(a,"signature","b")["inferred"]==9
    path=cache/key(a[4:21,:384,:384],"b")/"checksum.txt"
    path.write_text("corrupt")
    with pytest.raises(ValueError):run(a,"broken","b")
    assert not (tmp_path/"broken").exists()
