"""Cross-check the D01–D10 tables with standard Python and no source arrays."""
from pathlib import Path
import hashlib
import json
import math
import statistics
import sys


def check_external(root):
    x = json.loads((root/"external.json").read_bytes())
    assert x["crop"] == "PHerc0814"
    for file in ("adaptive.py","proof.py"):
        assert hashlib.sha256((root/file).read_bytes()).hexdigest() == x["methods"][file]
    r = x["results"]
    assert sorted(r) == [f"D{k:02}" for k in range(1,11)]
    a,b,c,d,e,f,g,h,i,j = [r[k] for k in sorted(r)]
    assert a["before"]-a["after"] == a["below_before"] == 19 and not a["below_after"]
    assert b["before"]-b["after"] == b["violations_before"] == 98 and not b["violations_after"]
    assert b["retained_ink"] == b["train_ink"] == 116108
    for cap in ("4","8","12","16"):
        assert all(z["used"] == int(cap) for z in c[cap].values())
        assert c[cap]["refined"]["ink"] >= max(z["ink"] for z in c[cap].values())
    assert [c["12"][k]["ink"] for k in ("disjoint","greedy","refined")] == [123441,124214,125129]
    assert d["chosen"] == d["possible"] and sum(bool(k) for k in d["greedy"]) == 5 < d["regions"]
    assert e["limited"]["xy"] <= e["nearest"]["xy"]*1.5
    assert e["unrestricted"]["test"] < e["limited"]["test"] < e["nearest"]["test"]
    assert abs(f["weighted_rate"]-f["unique_errors"]/f["unique_valid"]) < 1e-12
    assert (g["shared"],g["repeated"],g["differences"]) == (26,38,0)
    assert h["refined"] == 34 < min(h["row"],h["column"],h["greedy"])
    assert i["dense"]["saved_bytes"] == 4864356 < i["dense"]["independent"]
    assert i["sparse"]["saved_bytes"] == i["sparse"]["independent"]
    assert j["concurrent"] == ["commit","revision conflict"] and j["unchanged_after_rollback"]
    assert j["verified_after_edit_and_undo"] == 48
    print("Fixed policy follow-up checked separately on PHerc0814")


def check(path):
    report = json.loads(path.read_bytes())
    folder = Path(__file__).parent
    check_external(folder)
    original = json.loads((folder/"evidence.json").read_bytes())["crops"]
    extra = json.loads((folder.parent/"region-inputs.json").read_bytes())
    assert sorted(report) == [f"D{k:02}" for k in range(1,11)]
    assert len(original) == 3 and len(extra) == 5
    for item in report.values():
        for key in ("method","condition","measurement","reference"):
            assert isinstance(item[key],str) and item[key].strip()
        assert set(item["cases"]) == set(original)|set(extra)
    for name in sorted(set(original)|set(extra)):
        a,b,c,d,e,f,g,h,i,j = [report[k]["cases"][name] for k in sorted(report)]
        if name in extra:
            assert a["sha256"] == extra[name]
        else:
            assert a["before"] == original[name]["D01"]["rectangle_selected"]
            assert a["after"] == original[name]["D01"]["exact_selected"]
        assert a["before"] <= a["eligible"]
        assert a["below_after"] == 0 and a["before"]-a["after"] == a["below_before"]
        assert b["before"]-b["after"] == b["violations_before"]
        assert b["violations_after"] == 0 and b["retained_ink"] <= b["train_ink"]
        assert bool(b["before"]) == (name == "PHerc0009B")
        for cap in ("4","8","12","16"):
            trial = c[cap]
            for arm in trial.values():
                assert 0 < arm["used"] <= int(cap)
                assert 0 <= arm["missed_by_reader"] <= arm["ink"] <= arm["used"]*128**2
            assert trial["refined"]["ink"] >= max(trial["greedy"]["ink"],trial["disjoint"]["ink"])
        assert len(d["possible"]) == len(d["chosen"]) == len(d["greedy"]) == d["regions"]
        assert d["chosen"] == d["possible"] and min(d["chosen"]) > 0
        assert e["anchors"] == 8 <= e["available"]
        assert e["nearest"]["xy"] <= e["limited"]["xy"] <= 1.5*e["nearest"]["xy"]
        assert e["limited"]["fit"] <= e["nearest"]["fit"]+1e-10
        assert e["limited"]["test"] < e["nearest"]["test"]
        assert 0 <= f["unique_errors"] <= f["unique_valid"] <= f["repeated_valid"]
        assert f["unique_errors"] <= f["repeated_errors"] <= f["repeated_valid"]
        assert abs(f["weighted_rate"]-f["unique_errors"]/f["unique_valid"]) < 1e-12
        assert len(bytes.fromhex(f["reader_sha256"])) == 32
        assert g["sampled"] == c["12"]["refined"]["used"]
        assert g["checked_values"] == g["sampled"]*24*128**2 and g["differences"] == 0
        assert g["shared"] <= min(g["repeated"],g["full"]) and g["full"] == 64
        assert h["refined"] <= min(h["row"],h["column"],h["greedy"])
        assert h["verified"] == i["dense"]["samples"] == j["verified_after_edit_and_undo"] == 48
        assert i["sparse"]["samples"] == c["12"]["disjoint"]["used"]
        for key in ("sparse","dense"):
            r = i[key]
            assert r["raw"] == r["samples"]*25*128**2
            assert r[r["layout"]] == r["saved_bytes"] == min(r["tiles"],r["independent"])
        assert j["concurrent"] == ["commit","revision conflict"]
        assert j["unchanged_after_rollback"] and j["stale_after_undo_accepted_without_token"]
        assert not j["stale_after_undo_with_token"] and j["tiles"] > 1

    def rows(k):
        return list(report[k]["cases"].values())
    def total(k,*keys):
        values = rows(k)
        for key in keys:
            values = [v[key] for v in values]
        return sum(values)

    assert [total("D01",k) for k in ("before","after","below_before")] == [1988,1819,169]
    assert [total("D02",k) for k in ("before","after","retained_ink")] == [757,617,182510]
    for cap,expected in [(4,[389779,391365,396133]),(8,[603216,617044,619791]),
                         (12,[734417,760068,767379]),(16,[807072,849640,856842])]:
        assert [total("D03",str(cap),key,"ink") for key in ("disjoint","greedy","refined")] == expected
    assert total("D03","12","refined","missed_by_reader") == 178746
    assert total("D04","regions") == 25
    assert sum(1 for r in rows("D04") for v in r["greedy"] if v) == 20
    assert [round(total("D05",s,"test")/8,2) for s in ("nearest","scalar","unrestricted","limited")] == [49.06,41.0,28.16,30.94]
    assert round(max(abs(f["unique_errors"]/f["unique_valid"] - f["repeated_errors"]/f["repeated_valid"])
                     for f in rows("D06"))*100,3) == 10.151
    assert [total("D07",k) for k in ("shared","repeated","checked_values")] == [158,249,34603008]
    assert [total("D08",k) for k in ("row","column","greedy","refined")] == [361,316,316,264]
    assert sum(min(h["row"],h["column"],h["greedy"]) for h in rows("D08")) == 294
    assert [total("D09","dense",k) for k in ("independent","saved_bytes")] == [121009879,27619112]
    assert total("D09","sparse","independent") == total("D09","sparse","saved_bytes") == 22850743
    time_path = path.with_name("proof_times.json")
    timings = json.loads(time_path.read_bytes())
    assert set(timings) == set(report["D01"]["cases"])
    for row in timings.values():
        for key in ("row","refined","cached"):
            vals = row["D08"][key]
            assert len(vals) == 6 and all(0 < v and math.isfinite(v) for v in vals)
        for key in ("dense","sparse"):
            assert row["D09"][key]["build_ms"] > 0
    sums = [round(sum(statistics.median(r["D08"][k]) for r in timings.values()),2)
            for k in ("row","refined","cached")]
    print("D01–D10 verified across 8 regions. Sum of median Villa read times in ms (row, planned, reused)",sums)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    check(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name("proof.json"))
