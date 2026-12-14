"""One CPU update with a pointwise classifier and a full-pass weighted BCE."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from torch.utils.data import DataLoader

from example_bank import Bank


def train(bank, folder, batch_size=4):
    if bank.role != "train":
        raise ValueError("review examples cannot be used for training")
    torch.set_num_threads(1)
    torch.manual_seed(7)
    model = torch.nn.Linear(bank.depth, 1, dtype=torch.float64)
    reference = copy.deepcopy(model)
    raw = copy.deepcopy(model)
    optim = torch.optim.SGD(model.parameters(), lr=0.1)
    loader = DataLoader(bank, batch_size=batch_size, shuffle=False, drop_last=False)

    # Divide by a single denominator across ALL examples. No step between batches.
    mass = sum(float(batch["weight"].sum()) for batch in loader)
    if not mass:
        raise ValueError("no valid pixels")
    weighted_loss = 0.0
    for batch in loader:
        x = batch["image"].movedim(1, -1).double()/255
        y = batch["ink"].double()
        losses = bce(model(x).squeeze(-1), y, reduction="none")
        loss = (losses*batch["weight"]).sum()/mass
        loss.backward()
        weighted_loss += float(loss.detach())

    # Audit with a separate direct read of the original source.
    def array(name):
        return np.load(folder/(name+".npy"), mmap_mode="r", allow_pickle=False)

    volume, ink, sup, val = map(array, ("pooled", "inklabels", "supervision", "validation"))
    visits = np.zeros(sup.shape, dtype=np.int64)
    for b in bank.boxes:
        visits[b.roi] += 1
    if np.any((visits > 0) & (val > 0)):
        raise ValueError("reserved pixels in training CT")
    valid = (sup > 0) & (visits > 0)
    x = torch.from_numpy(volume[:, valid].T).double()/255
    y = torch.from_numpy(ink[valid] > 0).double()
    exact_loss = bce(reference(x).squeeze(-1), y)
    exact_loss.backward()
    multiplicity = torch.from_numpy(visits[valid])
    naive_loss = (bce(raw(x).squeeze(-1), y, reduction="none") * multiplicity).sum()/multiplicity.sum()
    naive_loss.backward()

    def gradient_error(network):
        return max(float((p.grad-q.grad).abs().max())
                   for p, q in zip(network.parameters(), reference.parameters()))

    if abs(weighted_loss-float(exact_loss.detach())) > 1e-11 or gradient_error(model) > 1e-11:
        raise ArithmeticError("weighted and direct computations differ")
    if abs(mass-int(valid.sum())) > 1e-8:
        raise ArithmeticError("weight denominator does not match the union")
    optim.step()
    return dict(examples=len(bank), batches=len(loader), unique_supervised=int(valid.sum()),
                supervised_visits=int(visits[valid].sum()), unweighted_loss=float(naive_loss.detach()),
                weighted_loss=weighted_loss, unique_loss=float(exact_loss.detach()),
                unweighted_gradient_error=gradient_error(raw), weighted_gradient_error=gradient_error(model),
                optimizer_steps=1, seed=7)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("crop", type=Path)
    args = parser.parse_args()
    print(json.dumps(train(Bank(args.bank), args.crop), indent=2, sort_keys=True))
