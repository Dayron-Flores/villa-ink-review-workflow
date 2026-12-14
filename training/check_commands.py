"""Exercise the application commands against source data. The example uses 98,304 fitting samples."""
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
import subprocess,sys,csv,json,argparse


def run(inputs,original,views,work):
    work.mkdir(parents=True)
    src=inputs/"PHerc0009B"
    score=original/"training/scores/PHerc0009B-native_state.npy"
    model=original/"training/replay/model.json"
    cfg=json.loads(model.read_bytes())
    ink=src/"inklabels.npy"
    ct=src/"pooled.npy"
    y,s,v=(np.load(src/(k+".npy"),allow_pickle=False)>0 for k in ("inklabels","supervision","validation"))
    train=s&~nd.maximum_filter(v,129)
    sample=np.zeros_like(train)
    sample.ravel()[np.random.default_rng(cfg["seed"]).permutation(np.flatnonzero(train))[:cfg["train_budget"]]]=True
    good=np.ones((24,*train.shape),bool)
    good[8:12,448:576,448:576]=False
    for name,value in (("train",sample),("valid",s&v),("frame",train),("observed",good)):
        np.save(work/(name+".npy"),value,allow_pickle=False)
    def cli(*args):
        subprocess.run([sys.executable,"-B",str(Path(__file__).with_name("operate.py")),*args],check=True)
    path=work/"gate.json"
    cli("fit",score,ink,work/"train.npy",work/"valid.npy",model,path)
    cli("apply",score,path,work/"target.npy")
    assert np.array_equal(np.load(work/"target.npy")>=.5,np.load(score)>=128)
    cli("sample",score,work/"frame.npy",work/"query.csv","--budget","1024")
    with (work/"query.csv").open() as f:
        rows=list(csv.DictReader(f))
        assert len(rows)==1024 and abs(sum(float(r["weight"]) for r in rows)-1)<1e-10
    cli("edges",ink,work/"frame.npy",work/"w.npy","--box","0","0","128","128")
    assert np.load(work/"w.npy").shape==(128,128)
    cli("fusion",model,score,ct,work/"observed.npy",work/"ct-score.npy")
    assert np.isnan(np.load(work/"ct-score.npy")).sum()==148**2
    test=views/"PHerc0841"
    cli("combine",test/"raw.npy",test/"transpose.npy",work/"pair.npy")
    assert np.array_equal(np.load(work/"pair.npy"),np.load(test/"pair.npy"))
    mask=np.zeros_like(train)
    mask[:64]=True
    np.save(work/"rim.npy",mask,allow_pickle=False)
    cli("rank",test/"raw.npy",work/"pair.npy",work/"rim.npy",work/"rank.npy")
    assert np.array_equal(np.load(work/"rank.npy")[~mask],np.load(test/"raw.npy")[~mask])
    print("All seven operational commands exercised")


if __name__=="__main__":
    if not __debug__:raise SystemExit("Require assertions")
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("inputs","original","views","work"):p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
