import argparse
import importlib
import pickle
from types import SimpleNamespace

import pytest
import torch

from cryodrgn import fft, models, utils


def small_model(mode, downfrac, encode_mode):
    return models.HetOnlyVAE(
        SimpleNamespace(D=65), 0, 8, 0, 8, 65**2, zdim=2,
        encode_mode=encode_mode, enc_type='vanilla', downfrac=downfrac,
        window_r=.75, templateres=32, image_center=mode, template_type='conv', rank=1)


@pytest.mark.parametrize('mode,downfrac', [('fft', .75), ('grid', .75), ('grid', 1.)])
def test_particle_center_and_pose_shift(monkeypatch, mode, downfrac):
    monkeypatch.setattr(models, 'ConvTemplate', lambda **kwargs: torch.nn.Identity())
    model = small_model(mode, downfrac, 'grad')
    n, crop = 64, model.down_vol_size
    z, y, x = torch.meshgrid(*[torch.arange(n) - n//2]*3, indexing='ij')
    volume = torch.exp(-(x*x + y*y + z*z)/18.)
    # Unequal XYZ offsets detect axis swaps and check the units of the pose shift.
    translation = torch.tensor([[2., -1., 3.]])
    for module, particle in [(model.encoder, volume[None, None]), (model.decoder, volume[None])]:
        spectrum = module.particle_fft(particle, translation)
        result = utils.crop_vol(fft.torch_irfft3_center(spectrum, center=True), crop).squeeze()
        centroid = torch.stack([(result.sum(dim=axes)*torch.arange(crop)).sum()/result.sum()
                                for axes in [(0, 1), (0, 2), (1, 2)]])
        expected = crop/2 - (.5 if mode == 'grid' else 0.) + downfrac*translation[0]
        torch.testing.assert_close(centroid, expected, atol=2e-4, rtol=0)


@pytest.mark.parametrize('command', ['train_tomo', 'train_tomo_dist', 'train_tomo_hvd'])
def test_center_persistence(command, monkeypatch, tmp_path):
    trainer = importlib.import_module('cryodrgn.commands.' + command)
    argv = ['particles.star', '--poses', 'poses.pkl', '-o', str(tmp_path)]
    if command == 'train_tomo_dist':
        argv += ['--split', 'split.pkl']
    parser = trainer.add_args(argparse.ArgumentParser())
    args = parser.parse_args(argv)
    args.real_data = True
    mode = models.resolve_image_center(args.image_center, None)
    assert mode == 'grid'
    warp_args = parser.parse_args(argv + ['--warp'])
    assert models.resolve_image_center(warp_args.image_center, None) == mode
    assert models.resolve_image_center(None, {}) == 'fft'
    monkeypatch.setattr(models, 'ConvTemplate', lambda **kwargs: torch.nn.Identity())
    model = small_model(mode, .75, 'fixed')
    trainer.save_config(args, SimpleNamespace(norm=(0., 1.)),
                        SimpleNamespace(D=65, extent=.5, ignore_DC=True), model, tmp_path/'config.pkl')
    with (tmp_path/'config.pkl').open('rb') as f:
        assert pickle.load(f)['model_args']['image_center'] == mode
    trainer.save_checkpoint(model, model.decoder, model.encoder, None, 0, None, None,
                            tmp_path/'weights.pkl', tmp_path/'z.pkl')
    checkpoint = torch.load(tmp_path/'weights.pkl')
    assert checkpoint['image_center'] == mode
    assert models.resolve_image_center(None, checkpoint) == mode
    explicit = parser.parse_args(argv + ['--image-center', 'fft'])
    assert models.resolve_image_center(explicit.image_center, checkpoint) == 'fft'
