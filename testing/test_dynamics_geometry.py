import argparse

import numpy as np
import pytest
import torch

from cryodrgn import dynamics, lie_tools, mrc, models, rigid_body
from cryodrgn.commands import analyze_dynamics as rank
from cryodrgn.commands import parse_multi_pose_star as prepare
from cryodrgn.commands.eval_vol import masks_params_from_checkpoint


def arc():
    t = torch.linspace(-10, 10, 10).deg2rad()
    return torch.stack([60*t.cos(), 60*t.sin(), 0*t], dim=1)


def test_offset_pivot_and_noisy_shallow_arc():
    points = arc()
    pivot = torch.tensor([0., 0., 18.])
    fit = dynamics.fit_rotation_axis(points, pivot)
    assert fit['well_defined']
    assert fit['swept_angle'] == pytest.approx(20, abs=.01)
    torch.testing.assert_close(fit['axis'], torch.tensor([0., 0., 1.]))
    noise = torch.randn(points.shape, generator=torch.Generator().manual_seed(8)) * .3
    noisy = dynamics.fit_rotation_axis(points + noise, pivot)
    assert not noisy['plane_resolved'] and not noisy['well_defined']
    assert noisy['dispersion'] < 15


@pytest.mark.parametrize('motion', ['translation', 'hinge', 'hinge plus drift'])
def test_rank_relative_motion(motion):
    a = arc()
    b = a * torch.tensor([-1, 1, 1])
    pivot = torch.tensor([30., 0., 0.])
    a, b = a - pivot, b + pivot
    drift = torch.linspace(-2, 2, len(a))[:, None] * torch.tensor([0., 1., 0.])
    if motion == 'translation':
        a, b = pivot + drift, -pivot + drift
    elif motion == 'hinge plus drift':
        a, b = a + drift, b + drift
    bodies = [dict(trajectory=t, **dynamics.fit_rotation_axis(t, p),
                   **dynamics.trajectory_stats(t)) for t, p in [(a, -pivot), (b, pivot)]]
    label, score, *_ = rank.verdict(bodies)
    if motion == 'translation':
        assert 'common translation' in label and score < 1
    else:
        assert label == 'CLEAN HINGE' and score >= 1


@pytest.mark.parametrize('render_apix', [1., 2.])
def test_commands_share_physical_coordinates(tmp_path, render_apix):
    # A stationary body exactly at its own pivot. Masks have a larger field of
    # view; changing render sampling must preserve the physical COM in the pkl.
    masks_star = tmp_path/'masks.star'
    masks_star.write_text('data_\nloop_\n_rlnBodyMaskName\n_rlnBodyRotateRelativeTo\nmask.mrc 1\n')
    particles = tmp_path/'particles.star'
    particles.write_text('data_\nloop_\n_rlnAngleRot\n_rlnAngleTilt\n_rlnAnglePsi\n0 0 0\n')
    mask = np.zeros((20, 20, 20), np.float32)
    mask[8:12, 8:12, 10:14] = 1
    mrc.write(str(tmp_path/'mask.mrc'), mask, Apix=1., is_vol=True)
    for i in range(4):
        mrc.write(str(tmp_path/f'reference{i}.mrc'), np.ones((12,)*3, np.float32),
                  Apix=render_apix, is_vol=True)
    args = prepare.add_args(argparse.ArgumentParser()).parse_args([
        str(particles), '--masks', str(masks_star), '-D', '40', '--Apix', '.5',
        '--volumes', str(tmp_path), '--num-volumes', '4', '--bodies', '1', '--origin-rel', '0'])
    prepare.main(args)
    params = torch.load(tmp_path/'mask_params.pkl')
    assert params['geometry_version'] == 2
    frame = params['orient_bodies'][0]
    torch.testing.assert_close(frame @ frame.T, torch.eye(3))
    torch.testing.assert_close(frame.det(), torch.tensor(1.))
    com = params['com_bodies'][0]
    torch.testing.assert_close(com, torch.tensor([4., 0., 0.]), atol=1e-5, rtol=0)
    masks, coms, parents, apix = rank.load_bodies(str(masks_star))
    body, = rank.analyze_series(str(tmp_path), masks, coms, parents, 4, apix)
    torch.testing.assert_close(body['trajectory'][0]*render_apix/.5, com)
    assert body['lever'] < 1e-5 and not body['well_defined']


def test_affine_rotation_replay_and_mirror():
    vec = np.array([2., -4., 3.])
    rotation = rigid_body.quat_to_matrix(vec)
    q = torch.tensor([16., *vec], dtype=torch.float64)[None]
    np.testing.assert_allclose(rotation, lie_tools.quaternions_to_SO3_wiki(q)[0].numpy())
    head = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.LeakyReLU(.2),
                               torch.nn.Linear(4, 18)).double()
    state = {'template.affine_out.' + k: v for k, v in head.state_dict().items()}
    orient = np.stack([rotation, rotation.T])
    state['principal_axes'] = torch.tensor(orient)
    conf = np.array([-.8, .4])
    affine, bodies = rigid_body.load_affine_head(state)
    params = head(torch.tensor(conf)).detach().reshape(3, 6)
    q = torch.cat([torch.full((2, 1), 16., dtype=params.dtype), params[:2, :3]], dim=1)
    expected = orient.transpose(0, 2, 1) @ lie_tools.quaternions_to_SO3_wiki(q).numpy() @ orient
    np.testing.assert_allclose(rigid_body.body_rotations(conf, affine, orient, bodies), expected)
    mirror = np.diag([1., 1., -1.])
    axis = rigid_body.rotation_axis(rotation)
    np.testing.assert_allclose(rigid_body.flip_axis(axis),
                               rigid_body.rotation_axis(mirror @ rotation @ mirror))
    np.testing.assert_allclose(rigid_body.flip_vector(vec), mirror @ vec)


@pytest.mark.parametrize('version', [1, 2])
def test_lever_rotation_and_export(monkeypatch, tmp_path, version):
    n = 32
    class Template(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()

        def forward(self, z):
            # A linear ramp makes a sampling displacement directly measurable.
            volume = torch.arange(n).float().expand(1, 1, n, n, n)
            rotations = torch.tensor([16., 0., 0., 0.]).expand(1, 3, 4)
            translations = torch.tensor([0., 0., 16.]).expand(1, 3, 3)
            return volume, (rotations, translations)

    monkeypatch.setattr(models, 'ConvTemplate', Template)
    frames = torch.eye(3).repeat(2, 1, 1)
    params = dict(com_bodies=torch.zeros(2, 3), in_relatives=torch.zeros(2, 3),
                  rotate_directions=torch.tensor([[4., 0., 0.]]).repeat(2, 1),
                  orient_bodies=frames, principal_axes=frames, radii_bodies=torch.ones(2, 3))
    if version == 2:
        params['geometry_version'] = 2
    decoder = models.VanillaDecoder(n+1, masks_params=params, template_type='conv',
                                    render_size=n, down_vol_size=n, templateres=n)
    z90 = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    dx = 4 if version == 2 else 4/decoder.scale
    displacement = decoder.body_displacement(z90.expand(2, 3, 3))
    torch.testing.assert_close(displacement[0]*(n-1)/2, torch.tensor([-dx, dx, 0.]))
    decoder.save(str(tmp_path/'result'))
    volume, _ = mrc.parse_mrc(str(tmp_path/'result.mrc'))
    assert volume[16, 16, 16] == pytest.approx(16-dx, abs=1e-5)
    state = decoder.state_dict()
    assert masks_params_from_checkpoint(state, n)['geometry_version'] == version
    models.validate_blend_radius_on_resume(decoder, state)
    with pytest.raises(ValueError, match="geometry version"):
        models.validate_blend_radius_on_resume(decoder, dict(state, geometry_version=3-version))
