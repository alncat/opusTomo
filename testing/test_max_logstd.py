import argparse
import importlib
import pickle
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from cryodrgn.models import Encoder, HetOnlyVAE, resolve_max_logstd


def test_bounded_posterior(monkeypatch):
    encoder = Encoder.__new__(Encoder)
    nn.Module.__init__(encoder)
    encoder.mu = nn.Linear(4, 4, bias=False)
    nn.init.zeros_(encoder.mu.weight)
    encoder.logstd = nn.Identity()
    encoder.max_logstd = 2.
    monkeypatch.setattr(torch, 'randn', torch.ones)
    raw = torch.tensor([[-12., 1., 1000., 500.]], requires_grad=True)
    result = encoder.posterior(raw, ['kldiv'])
    expected = torch.tensor([[-12., 1., 2., 2.]])
    torch.testing.assert_close(result['z_logstd'], expected)
    torch.testing.assert_close(result['z'], expected.exp())
    variance_sum = (2 * expected).exp().sum(-1)
    torch.testing.assert_close(result['losses']['std2'], variance_sum)
    kl = result['losses']['kldiv']
    torch.testing.assert_close(kl, -expected.sum(-1) + .5 * variance_sum)
    kl.backward()
    expected_grad = (2 * expected).exp() - 1.
    expected_grad[:, 2:] = 0.
    torch.testing.assert_close(raw.grad, expected_grad)
    encoder.eval()
    torch.testing.assert_close(encoder.posterior(raw, [])['z'], result['z_mu'])
    encoder.train()
    encoder.max_logstd = None
    torch.testing.assert_close(encoder.posterior(expected + 1., [])['z'], (expected + 1.).exp())


@pytest.mark.parametrize('command', ['train_tomo', 'train_tomo_dist', 'train_tomo_hvd'])
def test_logstd_persistence(command, tmp_path, monkeypatch):
    trainer = importlib.import_module('cryodrgn.commands.' + command)
    parser = trainer.add_args(argparse.ArgumentParser())
    argv = ['particles.star', '-o', str(tmp_path), '--poses', 'poses.pkl']
    if command == 'train_tomo_dist':
        argv += ['--split', 'split.pkl']
    assert parser.parse_args(argv).max_logstd is None
    args = parser.parse_args(argv + ['--max-logstd', '2'])
    args.real_data = True
    lattice = SimpleNamespace(D=17, extent=.5, ignore_DC=True)
    decoder = nn.Identity()
    decoder.Apix = 1.
    monkeypatch.setattr('cryodrgn.models.get_decoder', lambda *a, **kw: decoder)
    model = HetOnlyVAE(lattice, 0, 8, 0, 8, 289, encode_mode='grad',
                       downfrac=1., window_r=1., max_logstd=args.max_logstd)
    assert model.encoder.max_logstd == 2.
    trainer.save_config(args, SimpleNamespace(norm=(0., 1.)), lattice, model, tmp_path/'config.pkl')
    with (tmp_path/'config.pkl').open('rb') as f:
        assert pickle.load(f)['model_args']['max_logstd'] == 2.
    saved = {}
    monkeypatch.setattr(torch, 'save', lambda checkpoint, path: saved.update(checkpoint))
    trainer.save_checkpoint(model, model.decoder, model.encoder, None, 0, None, None,
                            tmp_path/'weights.pkl', tmp_path/'z.pkl')
    assert resolve_max_logstd(None, saved) == 2.
    assert resolve_max_logstd(0., saved) == 0.
    assert resolve_max_logstd(float('inf'), saved) is None
    assert resolve_max_logstd(None, {}) is None
