"""Choose one depth from a labeled crop and skip the other Reader forward passes."""

import argparse
import json
from pathlib import Path

import numpy as np

import ink
import predict


def choose(recipe, labels, supervision, output):
    """Select by Brier loss over exactly the same labeled pixels."""
    if json.loads(recipe.read_text()) != predict.tile_recipe():
        raise ValueError('Expected the intact three-depth calibration recipe')
    shape, models, _, fade = ink.recipe(recipe)
    truth = ink.binary(ink.read(labels), shape)
    use = ink.binary(ink.read(supervision), shape)
    if not truth[use].any() or truth[use].all():
        raise ValueError('Need both supervised classes')
    loss = {}
    for key, model in models.items():
        p = ink.combine_band(shape, {key:model}, 1, fade, 0, shape[0])[0]
        if not np.isfinite(p[use]).all():
            raise ValueError('Calibration maps need full labeled support')
        loss[key] = float(np.mean((p[use].astype('f8')-truth[use])**2))
    winner = min(loss, key=loss.get)
    with ink.publish(output) as out:
        ink.write_json(out/'selection.json',dict(reader=predict.READER, loss=loss,
            labeled=int(use.sum()), start=int(winner.split('_')[1])))


def apply(selection, inputs, case, checkpoint, output):
    """Run only the selected 17-plane window. The target needs no labels."""
    profile = json.loads(selection.read_text())
    start = profile['start']
    if (profile['reader'] != predict.READER or type(start) is not int or
            start not in (3,4,5) or Path(case).name != case or case in ('', '.', '..')):
        raise ValueError('Invalid plan or crop name')
    with ink.publish(output) as out:
        predict.run(inputs, checkpoint, out, starts=(start,), cases=(case,))
        ink.fuse(out/case/'recipe.json', out/'map')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    fit = commands.add_parser('choose', help=choose.__doc__)
    fit.set_defaults(fn=choose)
    for name in ('recipe','labels','supervision','output'):
        fit.add_argument(name, type=Path)
    run = commands.add_parser('apply', help=apply.__doc__)
    run.set_defaults(fn=apply)
    for name in ('selection','inputs','case','checkpoint','output'):
        run.add_argument(name, type=str if name == 'case' else Path)
    args = vars(parser.parse_args())
    args.pop('fn')(**args)
