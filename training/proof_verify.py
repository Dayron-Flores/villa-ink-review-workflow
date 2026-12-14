"""Cross-check numerical evidence without a GPU, CT files or a Python ML stack."""
from pathlib import Path
import math, json, statistics, hashlib


root=Path(__file__).parent
def read(name):return json.loads((root/name).read_bytes())


def check():
    if not __debug__:raise SystemExit("Require assertions")
    for line in (root/"frozen.txt").read_text().splitlines():
        digest,name=line.split("  ",1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
    prior=read("locked.json")
    actual=read("proof.json")
    separate=read("external.json")
    inc=read("incremental.json")
    prevalence=read("prevalence.json")
    assert set(inc)==set(prior)|{"PHerc0814"}==set(prevalence["cases"])
    for q,cases in [(actual,set(prior)),(separate,{"PHerc0814"})]:
        assert set(q)=={f"T{i:02}" for i in range(1,11)}
        t=lambda i:q[f"T{i:02}"]
        assert t(2)["measurement"]["max_abs_fit_difference"]<1e-12
        assert t(2)["measurement"]["count_bytes"]==4096
        assert t(8)["measurement"]["selected"]=="locked_iso"
        assert set(t(8)["measurement"]["rejected"])=={"beta","isotonic"}
        for k,r in q.items():
            assert all(r[x] for x in ("condition","reference","method","cases"))
            assert set(r["cases"])==({"PHerc0009B"} if k=="T06" else
                cases|{"PHerc0009B"} if k=="T07" else cases)
        for name in cases:
            row=lambda i:t(i)["cases"][name]
            for i in (1,2,8):
                out=row(i)["selected" if i==8 else "protected"]
                raw=row(i)["raw"]
                assert all(out[k]==raw[k] for k in ("ap","f1","errors","ink","n"))
                assert out["brier"]<raw["brier"]
                assert row(i)["selected_flips" if i==8 else "flips"]==0
            assert row(2)["protected"]==row(8)["selected"]
            assert row(3)["protected_interior_changes"]==0
            assert row(4)["changed_bins"]==row(4)["masked_changes_outside"]==0
            assert row(4)["global_changes_outside"]>0
            assert row(5)["naive_contaminated"]==row(5)["naive_kept"]-row(5)["kept"]==5520
            assert row(5)["contaminated"]==0 and row(5)["max_difference"]<=1e-6
            assert row(7)["errors"]==row(7)["masked_leaks"]==0
            assert row(9)["pair_changed"]==0 and row(9)["native_changed"]>0
            assert row(9)["scores"]["raw"]==row(1)["raw"]==row(3)["whole"]["raw"]
            assert set(row(10))=={"73","191"}
            for b,d in row(10).items():
                assert len(d["unequal"])==11 and not any(d["unequal"].values())
                assert d["maximum_input_rows"]==int(b)+80<d["height"]
            for tag,n in (("center",1),("seam",4)):
                e=inc[name][tag]
                assert e["full"]["inferred"]==9 and e["update"]["inferred"]==n
                assert e["update"]["hits"]==9-n
                assert e["update"]["digest"]==e["full"]["digest"]!=e["original"]["digest"]
                assert e["missed_classes"]>e["unequal"]==0
            if name in prior:
                assert prior[name]["beta"]["after"]==row(1)["protected"]["brier"]
            else:
                assert row(1)["raw"]["n"]==read("reserved.json")["supervised"]==504226
                assert row(9)["scores"]["pair"]["ap"]<row(9)["scores"]["raw"]["ap"]
                assert row(3)["rim"]["protected"]["ap"]<row(3)["rim"]["raw"]["ap"]
    assert sum(a[k]["missed_classes"] for a in inc.values() for k in a)==8806
    assert sum(a[k]["update"]["inferred"] for a in inc.values() for k in a)==40
    wins=0
    for name,e in prevalence["cases"].items():
        assert math.isclose(e["positive"]/e["supervised"],e["truth"])
        for n,r in e["budgets"].items():
            for method,d in r.items():
                assert len(d["estimates"])==100
                assert math.isclose(statistics.mean(abs(x-e["truth"]) for x in d["estimates"]),d["mae"])
                assert math.isclose(statistics.mean((x-e["truth"])**2 for x in d["estimates"]),d["rmse"]**2)
            assert r["T06"]["mae"]<r["uniform"]["mae"]
            wins+=r["T06"]["mae"]<r["binary"]["mae"]
    assert wins==18
    print("T01-T10 records checked, with negative results, 16 local updates and 7,200 sampling estimates")


if __name__=="__main__":check()
