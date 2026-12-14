"""Audit the release and all component results without installing dependencies."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import re

root = Path(__file__).resolve().parent
if not __debug__:
    raise SystemExit("Run with Python assertions enabled")
for line in (root/"SHA256SUMS").read_text().splitlines():
    sha,rel=line.split("  ",1)
    f=(root/rel).resolve()
    assert f.is_relative_to(root) and hashlib.sha256(f.read_bytes()).hexdigest()==sha,rel
print("Manifest verified",flush=True)
for component,tag in (("data","D"),("training","T"),("inference","I")):
    folder=root/component
    refs=re.findall(r"^\| ("+tag+r"\d\d) \|",(folder/"README.md").read_text(encoding="utf-8"),re.M)
    assert refs==[f"{tag}{i:02}" for i in range(1,11)],refs
    subprocess.run([sys.executable,"-I","-B",str(folder/"verify.py")],check=True)
results=json.loads((root/"review.json").read_text())
totals=[0,0,0]
for name in ("PHerc0500P2","PHerc0841"):
    trial=results[name]
    values=trial["depth"]
    expected=values["random_expected_errors"]
    assert values["windows"]==8 and values["total_errors"]*8/64==expected
    for field in ("total_errors","total_supervised","windows","random_expected_errors"):
        assert trial["combined"][field]==values[field]
    for k in ("combined","depth"):
        d=trial[k]
        assert d["selected_fraction"]==d["selected_errors"]/d["selected_supervised"]
    totals[0]+=values["selected_errors"]
    totals[1]+=expected
    totals[2]+=trial["combined"]["selected_errors"]
assert totals==[53543,21859,7120]
print("Three groups of ten and the end-to-end review checks passed")

import math
for component in ("queue","bridge"):
    subprocess.run([sys.executable,"-I","-B",str(root/component/"verify.py")],check=True)
read=lambda rel: json.loads((root/rel).read_bytes())
r=read("replication.json")
regions=read("region-inputs.json")
assert len(regions)==5 and regions.keys()==r["cases"].keys()
for case,c in r["cases"].items():
    assert 0<c["ink"]<c["n"]<=1024**2
    for b,entries in c["review"].items():
        assert entries["random"]["errors"]==int(b)/64*c["raw_errors"]
        assert entries["random"]["support"]==int(b)/64*c["n"]
        for k,d in entries.items():
            assert 0<=d["errors"]<=d["support"]<=128**2*int(b)
for b,entries in r["summary"]["queues"].items():
    for k,d in entries.items():
        for field in ("support","errors"):
            assert sum(c["review"][b][k][field] for c in r["cases"].values())==d[field]
        assert d["rate"]==d["errors"]/max(1,d["support"])
for k,row in r["summary"]["heads"].items():
    for what in ("ap","precision","recall","brier","f1","fpr"):
        v=[c["heads"][k][what] for c in r["cases"].values()]
        m=[c["heads"]["raw"][what] for c in r["cases"].values()]
        assert math.isclose(sum(v)/5,row[what],abs_tol=1e-12)
        assert sum(a<b if what in ("brier","fpr") else a>b for a,b in zip(v,m))==row[what+"_wins"]
locked=read("training/locked.json")
assert set(locked)==set(regions)|set(results)
assert sum(l["n"] for l in locked.values())==3319246
for k,l in locked.items():
    assert l["pixels"]==1024**2
    for t in ("beta","isotonic"):
        assert 0<l[t]["after"]<l["raw"]<1
        assert l[t]["ap"]==l["ap"] and l[t]["restored_errors"]==l[t]["flips"]==0
        if k in regions:
            assert l["n"]==r["cases"][k]["n"]
            assert l[t]["before"]==r["cases"][k]["heads"][t]["brier"]
            assert l["raw"]==r["cases"][k]["heads"]["raw"]["brier"]
simple=read("controls.json")
assert simple.keys()==locked.keys()
for row in simple.values():
    for item in row.values():
        idx=item["indices"]
        assert len(idx)==len(set(idx))==8 and 0<=min(idx)<=max(idx)<64
        assert 0<=item["errors"]<=item["support"]<=8*128**2
assert sum(row["positive"]["errors"] for row in simple.values())==107935
assert sum(simple[k]["positive"]["errors"] for k in regions)==54559
job=read("job-check.json")
assert job["regions"]==job["changed_windows"]==job["counts"]["changed_ink"]==8
assert job["source_untouched"] and job["counts"]["changed_inside_validation"]==0
assert job["counts"]["validation_digest"]==read("bridge/bridge.json")["before"]["validation_digest"]
assert len(job["negative_controls"])==3
print("Spatial replication, simple controls, protected masks and real Villa round trip checked")

# Version 2. Run every functional check, including the fourth crop.
for cmd in (["data/proof_verify.py"],["training/proof_verify.py"],
            ["inference/proof_verify.py","--external","inference/external.json"]):
    subprocess.run([sys.executable,"-I","-B",*cmd],cwd=root,check=True)
for component,tag in (("data","D"),("training","T"),("inference","I")):
    folder=root/component
    d=read(component+"/proof.json")
    ext=read(component+"/external.json")
    e=ext.get("checks",ext.get("results",ext))
    ids={f"{tag}{i:02}" for i in range(1,11)}
    assert set(d)==set(e)==ids
    assert all(v.get("condition") and v.get("method") and v.get("reference")
               and v.get("cases") for v in d.values())
    refs=set(re.findall(r"^\| ("+tag+r"\d\d) \|",(folder/"PROOF.md").read_text(encoding="utf-8"),re.M))
    assert refs==ids,(component,refs)
ind=read("external_queue.json")
assert ind["case"]=="PHerc0814" and sum(ind["n"])==504226
assert sum(ind["errors"])/8==ind["random"]
for entry in ind["rankings"].values():
    w=entry["windows"]
    assert len(set(w))==len(w)==8 and min(w)>=0 and max(w)<64
    assert sum(ind["errors"][i] for i in w)==entry["disagreements"]
    assert sum(ind["n"][i] for i in w)==entry["annotated"]
assert ind["rankings"]["risk_supported"]["disagreements"]==11873
assert ind["rankings"]["positive"]["disagreements"]>ind["rankings"]["risk"]["disagreements"]
print("V2 checked. Thirty scoped operations, plus separate fourth-scroll evidence")
