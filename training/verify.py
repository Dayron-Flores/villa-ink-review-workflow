"""Audit the recorded transfer results without torch or the CT volumes."""
import csv,json,math,sys
from pathlib import Path
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
d=json.loads((p/"summary.json").read_text())
rows=list(csv.DictReader((p/"results.csv").open()))
if not __debug__:raise SystemExit("Enable checks")
assert len(rows)==24
for head,metrics in d["target_means"].items():
    sub=[r for r in rows if r["head"]==head]
    assert len(sub)==2 and len({r["case"] for r in sub})==2
    assert sum(int(r["n"]) for r in sub)==1593449
    for key,value in metrics.items():
        assert math.isclose(sum(float(r[key]) for r in sub)/2,value,abs_tol=1e-10)
    for r in sub:
        i,t,f,n=[int(r[k]) for k in ("ink","tp","fp","n")]
        for k,v in dict(f1=2*t/(i+t+f),precision=t/max(t+f,1),recall=t/i,fpr=f/(n-i)).items():
            assert math.isclose(float(r[k]),v,abs_tol=1e-10)
assert d["chosen"]=="beta" and abs(sum(d["mixture"].values())-1)<1e-9
v=d["target_means"]
assert v["raw"]["ap"]==v["selected"]["ap"]
assert v["selected"]["brier"]<v["raw"]["brier"]
assert v["selected"]["recall"]<v["raw"]["recall"]
for item in d["streaming"].values():
    assert item["histogram"]["changed_bins"]==0
    assert max(item["max_abs_error_by_head"].values())<2e-6
print("24 transfer rows, source selection, streaming and trade-offs checked")
