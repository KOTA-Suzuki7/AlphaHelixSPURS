"""Run the official single-mutation SPURS forward pass on the supplied parent structures.

Use the authors' py311 inference branch, single-mutation YAML and best.ckpt.
The full checkpoint contains the ESM trunk, so instantiate the documented
architecture locally and require a strict match to every model state key.
"""
import argparse
import csv
import hashlib
from pathlib import Path
from unittest.mock import patch

import esm
import torch
from omegaconf import OmegaConf
from spurs.inference import parse_pdb
from spurs.models.stability.spurs import SPURS
from spurs.models.stability.modules.esm2_adapter import ESM2WithStructuralAdatper

HERE = Path(__file__).resolve().parent
ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'


def build_decoder(args, name):
    assert name == 'esm2_t33_650M_UR50D'
    cfg = OmegaConf.merge(dict(num_layers=33, embed_dim=1280, attention_heads=20,
                               token_dropout=True), args)
    cfg.adapter_layer_indices = [i % cfg.num_layers for i in cfg.adapter_layer_indices]
    return ESM2WithStructuralAdatper(cfg, esm.Alphabet.from_architecture('ESM-1b'))


def main(args):
    torch.set_num_threads(4)
    cfg = OmegaConf.load(args.config)
    torch.manual_seed(cfg.train.seed)
    del cfg.model['_target_']
    with patch.object(ESM2WithStructuralAdatper, 'from_pretrained', side_effect=build_decoder):
        model = SPURS(cfg.model)
    # The official Lightning archive also serializes OmegaConf metadata.
    with args.checkpoint.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != '9a1fd0e0b123dc74cc394591034288348594aa9b2f4d152ad808a24d4cd5c642':
        raise ValueError('Expected the published single-mutation SPURS checkpoint')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False, mmap=True)
    state = {k.removeprefix('model.'):v for k,v in checkpoint['state_dict'].items() if k.startswith('model.')}
    model.load_state_dict(state, strict=True)
    model.eval()
    args.out.mkdir(exist_ok=True, parents=True)
    with args.parents.open() as f:
        names = [r['parent'] for r in csv.DictReader(f)]
    with torch.inference_mode():
        for count,name in enumerate(names,1):
            batch = parse_pdb(str(args.structures/name), Path(name).stem, 'A', cfg, device='cpu')
            values = model(batch, return_logist=True)
            seq = batch['seq']
            assert tuple(values.shape)==(len(seq),20) and torch.isfinite(values).all()
            assert all(values[i, ALPHABET.index(wt)].abs() < 1e-6 for i,wt in enumerate(seq))
            rows = [f'{wt}{i+1}{new} {values[i,j].item():.9g}\n' for i,wt in enumerate(seq)
                    for j,new in enumerate(ALPHABET) if wt != new]
            (args.out/(Path(name).stem+'_pred_mask.txt')).write_text(''.join(rows))
            if count % 50 == 0 or count==len(names):print(f'  SPURS scored {count}/{len(names)} structures.',flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('config','checkpoint','structures','out'):
        p.add_argument(arg, type=Path)
    p.add_argument('--parents', type=Path, default=HERE.parent/'data'/'parents.csv', help='CSV with a parent column')
    main(p.parse_args())
