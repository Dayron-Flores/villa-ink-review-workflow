"""Export edits to a new Villa segment on the exact prepared crop grid."""
import argparse
from dataclasses import astuple
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"data"))
from example_bank import Bank

NAMES = ("inklabels", "supervision", "validation")
KINDS = ("inklabels", "supervision_mask", "validation_mask")


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def read_source(folder):
    ct, ink, sup, val = [np.load(folder/(k+".npy"), mmap_mode="r", allow_pickle=False)
                         for k in ("pooled", *NAMES)]
    if ct.ndim != 3 or ct.shape[0] != 24 or ct.dtype != np.uint8:
        raise ValueError("use the prepared uint8 24-plane CT crop")
    for a in (ink, sup, val):
        if a.shape != ct.shape[1:] or a.dtype != np.uint8 or not ((a == 0) | (a == 255)).all():
            raise ValueError("expected co-registered 0/255 uint8 YX label arrays")
    return ct, ink, sup, val


def checked_state(folder, bank):
    ct, ink, sup, val = read_source(folder)
    if not bank.boxes or bank.depth != 24 or bank.shape != ct.shape[1:]:
        raise ValueError("bank and CT grids must match exactly")
    identity = dict(schema=1, role=bank.role, shape_zyx=list(ct.shape),
                    ct=digest(ct), ink=digest(ink), supervision=digest(sup), validation=digest(val),
                    boxes=digest(np.array([astuple(b) for b in bank.boxes], dtype="<i8")))
    initial = np.where(sup > 0, 1+(ink > 0), 0).astype("u1")
    current = initial.copy()
    token = None
    for j, b in enumerate(bank.boxes):
        if not np.array_equal(bank[j]["image"], ct[(slice(None), *b.roi)]):
            raise ValueError("bank CT does not match the source at its coordinates")
        state, rev = bank.snapshot(b)
        if token is not None and rev != token:
            raise ValueError("concurrent edit during export")
        if (state > 2).any():
            raise ValueError("invalid review state")
        token = rev
        current[b.roi] = state
    return (ct, ink, sup, val), identity, token, initial, current


def bind(folder, bank_path, anchor):
    """Call once on an unedited bank before enabling review."""
    _, identity, rev, initial, current = checked_state(folder, Bank(bank_path))
    if rev != 0 or not np.array_equal(initial, current):
        raise ValueError("binding requires an unedited bank matching the source masks")
    with anchor.open("x", encoding="utf-8") as f:
        json.dump(identity, f, indent=2, sort_keys=True)


def apply_edits(folder, bank_path, anchor):
    (ct, ink, sup, val), identity, rev, initial, current = checked_state(folder, Bank(bank_path))
    if identity != json.loads(anchor.read_bytes()):
        raise ValueError("source or bank geometry changed since binding")
    changed = current != initial
    if np.any(changed & (val > 0)):
        raise ValueError("reserved validation edit refused")
    y, s = ink.copy(), sup.copy()
    y[changed] = (current[changed] == 2).astype("u1") * 255
    s[changed] = (current[changed] > 0).astype("u1") * 255
    report = dict(revision=int(rev), changed_states=int(changed.sum()),
                  changed_ink=int((y != ink).sum()), changed_supervision=int((s != sup).sum()),
                  validation_pixels=int((val > 0).sum()), validation_digest=digest(val),
                  changed_inside_validation=int((((y != ink) | (s != sup)) & (val > 0)).sum()),
                  shape_zyx=list(ct.shape), crop_ct_digest=digest(ct))
    return ct, (y, s, val), report


def config(root, cache):
    from vesuvius.ink_detection.config import InkDataConfig
    return InkDataConfig.from_mapping(dict(
        mode="flat", patch_size=[17,128,128], patch_overlap=1.0,
        patch_min_labeled_coverage=0.0, out_dir=str(cache), image_normalization="none",
        dataloader_workers=1, datasets=[dict(segments_path=str(root/"segments"), segments=["tile"],
        volume_scale=0, surface_volume_path=str(root/"segments"/"tile"/"surface-volume.zarr"))]))


def write_segment(root, ct, masks):
    from vc_reader.reader import create_group
    from vesuvius.ink_detection.preprocessing.create_label_zarrs import convert_image
    from vesuvius.ink_detection.volume_io import open_volume
    seg = root/"segments"/"tile"
    seg.mkdir(parents=True)
    for name, mask in zip(KINDS, masks, strict=True):
        image = seg/f"tile_{name}.tif"
        tifffile.imwrite(image, mask, photometric="minisblack", metadata=None)
        converted = convert_image(image, levels=1, overwrite=False)
        if converted["status"] != "written" or not np.array_equal(tifffile.imread(image), mask):
            raise RuntimeError("TIFF conversion failed")
        z = open_volume(image.with_suffix(".zarr"), 0)
        if tuple(z.shape) != (65, *mask.shape) or not np.array_equal(z[32], mask):
            raise RuntimeError("label array failed round-trip")
    group = create_group(seg/"surface-volume.zarr", overwrite=False)
    vol = group.create_array("0", shape=ct.shape, chunks=(24,128,128), dtype=ct.dtype)
    vol[...] = ct
    if not np.array_equal(open_volume(seg/"surface-volume.zarr", 0)[:], ct):
        raise RuntimeError("surface CT changed during conversion")


def export(folder, bank_path, anchor, output):
    if output.exists():
        raise FileExistsError("choose a new export directory")
    ct, masks, report = apply_edits(folder, bank_path, anchor)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp)/"EXPORT"
        write_segment(staged, ct, masks)
        (staged/"counts.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
        if output.exists():
            raise FileExistsError("export destination appeared during conversion")
        staged.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("bind", "export"))
    for name in ("crop", "bank", "anchor"):
        parser.add_argument(name, type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()
    if args.operation == "bind":
        if args.output is not None:
            parser.error("bind takes crop, bank and anchor")
        bind(args.crop, args.bank, args.anchor)
    else:
        if args.output is None:
            parser.error("choose a new output directory")
        print(json.dumps(export(args.crop, args.bank, args.anchor, args.output), sort_keys=True))
