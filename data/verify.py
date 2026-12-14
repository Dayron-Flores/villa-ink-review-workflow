"""Cross-check the stored evaluation and produce machine-readable paired totals."""
import json
from pathlib import Path
import math
import sys


def audit_controls(folder, sources):
    rows = json.loads((folder/"challenge.json").read_bytes())
    timings = json.loads((folder/"timings.json").read_bytes())
    assert set(rows) == set(timings) == set(sources)
    for name, row in rows.items():
        original = sources[name]
        assert row["D01"][1] == [0.1, original["D01"]["rectangle_selected"],
                                  original["D01"]["exact_selected"]]
        assert row["D02"][2][1] == original["D02"]["kept"]
        c = row["D03"]
        assert c["marginal"] == original["D03"]["unique_after"]
        assert len(c["random"]) == 100 and max(c["random"]) < c["marginal"]
        assert c["top"] == original["D03"]["unique_before"]
        assert c["sensitivity"][2] == [12,12,c["disjoint"],12,c["marginal"]]
        assert row["D04"]["best"] == row["D04"]["representatives"]
        assert row["D05"]["profile"]["held_out_distance"] < row["D05"]["spatial"]["held_out_distance"]
        if name == "PHerc0009B":
            assert row["D06"]["visits"] > row["D06"]["unique"] > 0
            assert len(row["D06"]["trials"]) == 3
            for trial in row["D06"]["trials"]:
                assert trial["weighted_interior"]["gradient_error"] < 1e-11
                assert trial["weighted_interior"]["loss_error"] < 1e-11
                assert trial["unweighted"]["gradient_error"] > trial["weighted_padded"]["gradient_error"] > 1e-6
        assert row["D07"]["identical"] and row["D07"]["windows"] == 12
        assert row["D08"][1][-1] == original["D08"]["blocks_after"]
        for key in ("dense", "sparse"):
            item = row["D09"][key]
            assert item["identical"] and item["flat_bytes"] == item["samples"]*25*128**2
            assert item["smaller_tiles_bytes"] < item["bank_bytes"]
        assert row["D09"]["dense"]["bank_bytes"] == original["D09"]["bytes_after"]
        assert row["D09"]["sparse"]["bank_bytes"] > row["D09"]["sparse"]["flat_bytes"]
        last = row["D10"]
        assert last["concurrent"] == ["commit", "revision conflict"]
        assert last["unchanged_after_rollback"] and last["stale_after_undo_accepted_without_token"]
        assert not last["stale_after_undo_with_token"] and last["verified_after_edit_and_undo"] == 64
        clocks = timings[name]
        for runs, n in [(clocks["D07"],3), (clocks["D08"],3),
                        (clocks["D09"]["sparse"],5), (clocks["D09"]["dense"],5)]:
            for side in ("control_ms", "alternative_ms"):
                assert len(runs[side]) == n and all(0 < ms < math.inf for ms in runs[side])
    assert sum(r["D03"]["disjoint"] for r in rows.values()) == 381864
    assert sum(r["D08"][1][2] for r in rows.values()) == 195
    assert sum(r["D09"]["dense"]["smaller_tiles_bytes"] for r in rows.values()) == 20836352


def audit(folder):
    report = json.loads((folder/"evidence.json").read_bytes())
    training = json.loads((folder/"training.json").read_bytes())
    selection = json.loads((folder/"training-selection.json").read_bytes())
    sources = report["crops"]
    audit_controls(folder, sources)
    assert sorted(sources) == ["PHerc0009B", "PHerc0500P2", "PHerc0841"]
    assert selection["role"] == "train" and len(selection["boxes_yxhw"]) == training["examples"] == 24
    assert training["supervised_visits"] >= training["unique_supervised"] > 0
    assert training["weighted_gradient_error"] < 1e-11 < training["unweighted_gradient_error"]
    assert abs(training["unique_loss"]-training["weighted_loss"]) < 1e-11
    assert training["optimizer_steps"] == 1
    errors = []
    for name, row in sources.items():
        assert sorted(row) == [f"D{i:02}" for i in range(1, 11)]
        a, b, c, d, e, f, g, h, i, j = [row[k] for k in sorted(row)]
        assert a["rectangle_selected"]-a["below_density_before"] == a["exact_selected"]
        assert b["trainable"]-b["within_16_before"] == b["kept"]
        assert bool(b["trainable"]) == (name == "PHerc0009B")
        assert a["below_density_after"] == b["within_16_after"] == 0
        assert b["direct"] <= b["within_16_before"]
        assert len(c["selected_yxhw"]) == c["budget"] == 12
        curve = c["sensitivity"]
        assert [x["budget"] for x in curve] == [1, 4, 8, 12, 16, 24, 32]
        assert curve[0]["unique_before"] == curve[0]["unique_after"]
        assert all(x["used"] <= x["budget"] for x in curve)
        for key in ["unique_before", "unique_after"]:
            assert curve[3][key] == c[key]
            assert all(x[key] <= y[key] for x, y in zip(curve, curve[1:]))
        assert d["regions_after"] == d["regions"] == d["budget"] >= d["windows_used"]
        assert e["pairs"] == c["budget"] <= e["controls"]
        assert 0 <= e["mean_distance_after"] <= e["mean_distance_before"]
        assert math.isclose(f["fraction_before"], f["ink_visits"]/f["supervised_visits"])
        assert math.isclose(f["fraction_reference"], f["unique_ink"]/f["unique_supervised"])
        errors.append([abs(f[k]-f["fraction_reference"]) for k in ("fraction_before", "fraction_after")])
        assert errors[-1][1] < 1e-12
        assert g["elements_before"] == 96*1024**2
        assert g["elements_after"] == 4*g["output_values"] == c["budget"]*96*128**2
        assert g["disagreements"] == 0
        assert h["examples"] == i["checked"] == 64
        assert h["blocks_after"] <= h["blocks_before"]
        assert i["bytes_before"] == 25*128**2*i["checked"]
        assert i["bytes_after"] >= 25*i["sampled_pixels"]
        assert j["stale_before"] == j["views"]-1 and j["rejected_stale_edit"]
        assert j["stale_after"] == 0

    def totals(section, prefix):
        return [sum(r[section][prefix+"_"+suffix] for r in sources.values())
                for suffix in ("before", "after")]

    return {
        "D01_below_density": totals("D01", "below_density"),
        "D02_reserved_within_16": totals("D02", "within_16"),
        "D03_unique_supervised_ink": totals("D03", "unique"),
        "D04_regions_touched": totals("D04", "regions"),
        "D05_mean_distance": [v/len(sources) for v in totals("D05", "mean_distance")],
        "D06_max_absolute_fraction_error": list(map(max, zip(*errors))),
        "D07_native_elements": totals("D07", "elements"),
        "D08_block_requests": totals("D08", "blocks"),
        "D09_bytes": totals("D09", "bytes"),
        "D10_stale_views": totals("D10", "stale")
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    print(json.dumps(audit(root), indent=2))
