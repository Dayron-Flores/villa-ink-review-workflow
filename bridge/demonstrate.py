"""Exercise the label return path on independent copies of one real public crop."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch

from roundtrip import bind, config, digest, export, read_source
from example_bank import Box, create
from vesuvius.ink_detection.data.dataset import InkDataset
from vesuvius.ink_detection.preprocessing.create_label_zarrs import convert_image


def update(x, s, y):
    """Fixed one-step smoke test, independent of Reader or the Villa trainer."""
    torch.manual_seed(2026)
    model = torch.nn.Linear(17, 1, dtype=torch.float64)
    optim = torch.optim.SGD(model.parameters(), lr=0.1)
    pred = model(torch.from_numpy(x[:, s].T).double()/255)[:, 0]
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        pred, torch.from_numpy(y[s] > 0).double())
    loss.backward()
    optim.step()
    return float(loss.detach()), torch.cat([p.detach().view(-1) for p in model.parameters()]).numpy()


def inspect_export(root, cache, ct, masks):
    ink, sup, val = masks
    dataset = InkDataset(config(root.resolve(), cache.resolve()), do_augmentations=False)
    all_validation = hashlib.sha256()
    roles = {"validation": 0, "training": 0}
    samples = {}
    seen = np.zeros(ink.shape, bool)
    for i, patch in enumerate(dataset.patches):
        item = dataset[i]
        z, y, x, end, y1, x1 = patch.bbox
        assert (z, end) == (4, 21)
        roi = np.s_[y:y1, x:x1]
        image, labels, mask = [item[k][0].numpy() for k in ("image", "inklabels", "supervision_mask")]
        assert np.array_equal(image, ct[(slice(4,21), *roi)])
        assert np.array_equal(labels[8], ink[roi])
        assert not labels[:8].any() and not labels[9:].any()
        assert not mask[:8].any() and not mask[9:].any()
        expected = val[roi] if patch.is_validation else np.where(val[roi] > 0, 0, sup[roi])
        assert np.array_equal(mask[8], expected)
        role = "validation" if patch.is_validation else "training"
        roles[role] += 1
        samples[(role, y, x)] = (digest(image), digest(labels), digest(mask))
        if patch.is_validation:
            all_validation.update(memoryview(image))
            all_validation.update(memoryview(labels))
            all_validation.update(memoryview(mask))
        else:
            assert not ((mask[8] > 0) & (val[roi] > 0)).any()
            seen[roi] |= mask[8] > 0
            if (y, x) == (128, 256):
                loss, weights = update(image, mask[8] > 0, labels[8])
                direct = update(ct[(slice(4,21), *roi)], expected > 0, ink[roi])
                assert loss == direct[0] and np.array_equal(weights, direct[1])
    assert np.array_equal(seen, (sup > 0) & (val == 0))
    counts = dict(**roles, unique_training=int(seen.sum()), train_ink=int((seen & (ink > 0)).sum()),
                  validation_tensors_sha256=all_validation.hexdigest(), single_patch_loss=loss,
                  updated_parameters_sha256=digest(weights))
    return counts, samples, weights


def simulate(folder, manifest, work):
    torch.set_num_threads(1)
    ct, ink, sup, val = read_source(folder)
    spec = json.loads(manifest.read_bytes())["PHerc0009B"]
    for a, key in zip((ct,ink,sup,val), ("stack.npy", "labels/inklabels.png",
                                        "labels/supervision.png", "labels/validation.png"), strict=True):
        assert digest(a) == spec["checksums"][key]
    work.mkdir(parents=True)
    bank_file, anchor = work/"scratch.sqlite", work/"anchor.json"
    boxes = [Box(96,256,128,128), Box(128,256,128,128)]
    assert not any(val[b.roi].any() for b in boxes)
    bank = create(bank_file, ct, boxes, ink, sup, role="train")
    bind(folder, bank_file, anchor)
    report = dict(crop="PHerc0009B", simulated=True, source_level=2,
                  source_origin_yx=spec["origin_yx_l2"], local_villa_scale=0,
                  source_before_hashes=[digest(a) for a in (ct, ink, sup, val)],
                  villa_converter_sha256=hashlib.sha256(Path(inspect.getsourcefile(convert_image)).read_bytes()).hexdigest())

    original = work/"before"
    report["before"] = export(folder, bank_file, anchor, original)
    prior, original_rows, original_weights = inspect_export(original, work/"index_before", ct, (ink, sup, val))
    report["before"].update(prior)
    region = Box(128, 256, 96, 128)
    old, rev = bank.snapshot(region)
    after = old.copy()
    # Deterministic simulated edits wholly within both examples, away from reserved data.
    positives, negatives = np.flatnonzero(old == 2), np.flatnonzero(old == 1)
    after.flat[negatives[:32]] = 2
    after.flat[positives[:16]] = 1
    after.flat[negatives[32:48]] = 0
    assert np.count_nonzero(old != after) == 64
    bank.revise(region, old, after, revision=rev)
    expected_ink, expected_sup = ink.copy(), sup.copy()
    expected_ink[region.roi] = (after == 2).astype("u1") * 255
    expected_sup[region.roi] = (after != 0).astype("u1") * 255
    for j, b in enumerate(boxes):
        sample = bank[j]
        assert np.array_equal(sample["ink"], expected_ink[b.roi] > 0)
        assert np.array_equal(sample["weight"] > 0, expected_sup[b.roi] > 0)

    edited = work/"after"
    report["after"] = export(folder, bank_file, anchor, edited)
    revised, rows, new_weights = inspect_export(edited, work/"index_after", ct, (expected_ink, expected_sup, val))
    report["after"].update(revised)
    assert rows.keys() == original_rows.keys()
    delta = [k for k in rows if rows[k] != original_rows[k]]
    assert delta == [("training",128,256)]
    assert revised["validation_tensors_sha256"] == prior["validation_tensors_sha256"]
    assert revised["unique_training"] == prior["unique_training"] - 16
    assert revised["train_ink"] == prior["train_ink"] + 16
    report["changed_training_patches"] = len(delta)
    report["max_parameter_change"] = float(np.max(np.abs(new_weights-original_weights)))
    assert report["max_parameter_change"] > 0

    # Negative control on disposable review storage. No validation edit may be exported.
    y, x = map(int, np.argwhere(val > 0)[0])
    lock = Box(y, x, 1, 1)
    locked_file, cert = work/"locked.sqlite", work/"locked.json"
    locked = create(locked_file, ct, [lock], ink, sup)
    bind(folder, locked_file, cert)
    before, token = locked.snapshot(lock)
    locked.revise(lock, before, (before+1)%3, revision=token)
    try:
        export(folder, locked_file, cert, work/"refused")
    except ValueError as exc:
        assert "reserved validation" in str(exc)
    else:
        raise AssertionError("reserved edit was exported")
    assert not (work/"refused").exists()
    report["reserved_export_rejected"] = True
    assert [digest(a) for a in read_source(folder)] == report["source_before_hashes"]
    report["source_unchanged"] = True
    return report


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    args = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "manifest", "work"):
        args.add_argument(name, type=Path)
    opt = args.parse_args()
    result = simulate(opt.inputs/"PHerc0009B", opt.manifest, opt.work)
    (opt.work/"bridge.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    print("Round trip checked with synthetic edits, original files unchanged.")
