"""Build a review or training bank and freeze compressed snapshots."""
import argparse
from dataclasses import astuple
import json
from pathlib import Path

import numpy as np

from adaptive import improve_cover, local_controls, pack
from example_bank import Bank, create
from select_ink import density, grid, isolate


def build(folder, destination, role, count, size, ratio):
    def source(name):
        return np.load(folder/(name+".npy"), mmap_mode="r",allow_pickle=False)
    vol,ink,sup,val = map(source,("pooled","inklabels","supervision","validation"))
    if ink.shape != val.shape or ink.shape != sup.shape or vol.shape[1:] != ink.shape:
        raise ValueError("unregistered arrays")
    candidates = grid(sup.shape,size,32)
    valid = sup > 0
    if role=="train":
        candidates = isolate(candidates,val,16)
        valid &= val == 0
    positives = density(candidates,ink,valid)
    if not positives:
        raise ValueError("no eligible supervised ink on this split")
    selected = improve_cover(positives,valid & (ink > 0),count)
    if ratio is not None:
        selected += local_controls(vol,candidates,selected,ink,valid,ratio)
    return create(destination,vol,selected,ink,valid,side=32,role=role)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    s = sub.add_parser("build")
    s.add_argument("folder",type=Path)
    s.add_argument("destination",type=Path)
    s.add_argument("--role",choices=("train","review"),required=True)
    s.add_argument("--count",type=int,default=12)
    s.add_argument("--size",type=int,choices=(96,128),default=128)
    s.add_argument("--pair-ratio",type=float,help="include matched negatives within this total distance ratio")
    s = sub.add_parser("freeze")
    s.add_argument("bank",type=Path)
    s.add_argument("archive",type=Path)
    args = parser.parse_args()
    if args.action=="build":
        bank = build(args.folder,args.destination,args.role,args.count,args.size,args.pair_ratio)
        print(json.dumps(dict(role=bank.role,boxes_yxhw=list(map(astuple,bank.boxes)))))
    else:
        print(json.dumps(pack(Bank(args.bank),args.archive)))


if __name__=="__main__":
    main()
