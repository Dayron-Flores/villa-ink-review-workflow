"""Cross-check recorded bridge results with standard Python."""
from pathlib import Path
import json
import sys


def check(path):
    report = json.loads(path.read_bytes())
    a, b = report["before"], report["after"]
    assert report["crop"] == "PHerc0009B" and report["simulated"]
    assert report["source_level"] == 2 and report["local_villa_scale"] == 0
    assert report["source_origin_yx"] == [4480, 1664]
    assert report["source_unchanged"] and report["reserved_export_rejected"]
    assert a["shape_zyx"] == b["shape_zyx"] == [24, 1024, 1024]
    assert a["crop_ct_digest"] == b["crop_ct_digest"] == report["source_before_hashes"][0]
    assert a["validation_digest"] == b["validation_digest"] == report["source_before_hashes"][3]
    assert a["validation_tensors_sha256"] == b["validation_tensors_sha256"]
    assert a["changed_inside_validation"] == b["changed_inside_validation"] == 0
    assert a["validation_pixels"] == b["validation_pixels"] == 181931
    assert a["training"] == b["training"] == 58
    assert a["validation"] == b["validation"] == 16
    assert a["changed_states"] == a["revision"] == 0 and b["revision"] == 1
    assert b["changed_states"] == 64 and b["changed_ink"] == 48 and b["changed_supervision"] == 16
    assert b["unique_training"] == a["unique_training"]-16
    assert b["train_ink"] == a["train_ink"]+16
    assert a["updated_parameters_sha256"] != b["updated_parameters_sha256"]
    assert report["changed_training_patches"] == 1 and 0 < report["max_parameter_change"] < 1
    print("Bridge checks passed. Simulated edits, one changed training patch and 16 identical validation samples.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    check(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name("bridge.json"))
