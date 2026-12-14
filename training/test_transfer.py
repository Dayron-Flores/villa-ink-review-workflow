import numpy as np
import pytest
import json
from transfer import features,fit,match_histogram,predict,check,forward


@pytest.fixture(scope="module")
def demo():
    rng=np.random.default_rng(42)
    a=rng.integers(0,256,(327,201),dtype=np.uint8)
    b=rng.integers(0,256,(24,*a.shape),dtype=np.uint8)
    y=(a>138) ^ (rng.random(a.shape)>.89)
    s=np.ones_like(y)
    s[:4]=False
    v=np.zeros_like(y)
    v[-64:]=True
    m=fit(a,b,y,s,v)
    return a,b,y,s,v,json.loads(json.dumps(m))


def test_monotonic(demo):
    m=demo[-1]
    t=m["models"]["isotonic"]["table"]
    assert len(t)==256 and np.all(np.diff(t)>=0)


def test_lut(demo):
    a=demo[0]
    m=demo[-1]["models"]["beta"]
    f=forward(m,{},a)
    assert f.dtype==np.float32 and f.min()>=0 and f.max()<=1


def test_source_selection(demo):
    m=demo[-1]
    stats=m["validation"]
    assert stats[m["chosen"]]["ap"]>=stats["raw"]["ap"]-0.005
    assert stats[m["chosen"]]["brier"]<=stats["raw"]["brier"]
    assert abs(sum(m["mixture"].values())-1)<1e-8


def test_source_separation(demo):
    a,b,y,s,v,m=demo
    # Validation can change the choice and blend, never a fitted head.
    alt=fit(a,b,y^v,s,v)
    assert alt["models"]==m["models"]


@pytest.mark.parametrize("head",["ct","spatial","fusion","active","edge","mix"])
def test_halos(demo,head):
    a,b,*_,m=demo
    out=np.empty_like(a,dtype="f")
    ref=np.empty_like(out)
    predict(m,a,b,[head],31,{head:out})
    predict(m,a,b,[head],len(a),{head:ref})
    np.testing.assert_allclose(out,ref,rtol=0,atol=2e-6)


def test_bad_inputs(demo):
    a,b,*_,m=demo
    with pytest.raises(ValueError):check(a,b[:12])
    with pytest.raises(ValueError):check(a[1:],b)
    with pytest.raises(ValueError):check(a.astype(np.float32),b)
    with pytest.raises(ValueError):predict(m,a,None,["fusion"],16,{})
    with pytest.raises(ValueError):match_histogram(a,np.full(a.shape,np.nan))


def test_ties(demo):
    a=demo[0]
    out=match_histogram(a,np.ones_like(a))
    assert np.array_equal(out.ravel(),np.sort(a.ravel()))
