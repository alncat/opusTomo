import argparse
import json

import numpy as np
import torch

from cryodrgn import utils
from cryodrgn.commands import analyze


def run_analysis(workdir, *options):
    parser = analyze.add_args(argparse.ArgumentParser())
    args = parser.parse_args([str(workdir), '0', '--vanilla', '--skip-vol',
                              '--ksample', '2', *options])
    analyze.main(args)


def test_pc_limit_two_dimensions(tmp_path):
    z = np.random.default_rng(1).normal(size=(32, 2))
    torch.save({'mu': torch.from_numpy(z)}, tmp_path / 'z.0.pkl')
    run_analysis(tmp_path, '--pc', '12')
    out = tmp_path / 'analyze.0'
    assert json.loads((out / 'analyze_config.json').read_text())['num_pcs'] == 2
    assert np.loadtxt(out / 'pc2/z_pc.txt').shape == (10, 2)
    assert not (out / 'pc3').exists()


def test_pc_limit_independent_latent_spaces(tmp_path, monkeypatch):
    torch.save({'mu': torch.zeros(32, 3), 'multi_mu': torch.zeros(32, 6)}, tmp_path / 'z.0.pkl')
    counts = []
    monkeypatch.setattr(analyze, 'analyze_zN', lambda *a, **kw: counts.append(kw['num_pcs']))
    run_analysis(tmp_path, '--pc', '5')
    assert counts == [3, 5]


def test_pc_limit_filtered_analysis(tmp_path):
    z = np.random.default_rng(2).normal(size=(32, 3))
    torch.save({'mu': torch.from_numpy(z)}, tmp_path / 'z.0.pkl')
    previous = tmp_path / 'analyze.0'
    clusters = previous / 'kmeans2'
    clusters.mkdir(parents=True)
    utils.save_pkl(z[:, :2], previous / 'umap.pkl')
    utils.save_pkl(np.arange(len(z)) % 2, clusters / 'labels.pkl')
    utils.save_pkl(z[:2], clusters / 'centers.pkl')
    np.savetxt(clusters / 'centers_ind.txt', [0, 1], fmt='%d')
    run_analysis(tmp_path, '--pc', '12', '--kpc', '2:0')
    out = tmp_path / 'analyze.filter.0'
    assert json.loads((out / 'analyze_config.json').read_text())['num_pcs'] == 3
    assert np.loadtxt(out / 'pc3/z_pc.txt').shape == (10, 3)
    assert not (out / 'pc4').exists()
