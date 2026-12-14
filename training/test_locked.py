import json
import numpy as np
import tifffile
import pytest
from locked import table, convert, restore


def model(v):
    return {"models":{"beta":{"table":v}}}


@pytest.mark.parametrize("level",[0,0.5,1])
def test_constant(level):
    x=np.arange(256,dtype="u1")
    t=table(model([level]*256))
    assert np.all(t[:-1]<t[1:])
    assert np.array_equal(t>=0.5,x>=128)
    assert np.array_equal(restore(t,t),x)


def test_refuse():
    for a in ([1,0]*128,[1.001]*256,[np.nan]*256,[1]*255):
        with pytest.raises(ValueError):
            table(model(a))


def test_io(tmp_path):
    a=np.arange(512,dtype="u1").reshape(16,32)
    path=tmp_path/"a.npy"
    np.save(path,a,allow_pickle=False)
    t=table(model([.3]*256))
    dst=tmp_path/"b.tif"
    convert(path,dst,t,rows=7)
    assert np.array_equal(tifffile.imread(dst),t[a])
    with pytest.raises(FileExistsError):
        convert(path,dst,t)
    output=tmp_path/"c.tif"
    convert(dst,output,t,True,55)
    assert np.array_equal(tifffile.imread(output),a)
    with pytest.raises(ValueError):
        convert(dst,tmp_path/"bad.tif",table(model([.8]*256)),True)
    assert not (tmp_path/"bad.tif").exists()
