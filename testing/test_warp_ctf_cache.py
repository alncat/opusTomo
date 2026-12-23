import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from cryodrgn import dataset, mrc, starfile


def write_csv(path, scale):
    path.write_text(','.join(starfile._WARP_CTF_COLUMNS)
                    + f'\n0,-1e-6,300000,0.0027,0.1,0,{scale},0,0\n')


def write_star(folder, names=('p',)):
    path = folder / 'particles.star'
    path.write_text('data_\nloop_\n_rlnImageName #1\n_rlnCtfImage #2\n'
                    + ''.join(f'vol.mrc {name}.mrc\n' for name in names))
    return path


def read(star, cache, **kwargs):
    return starfile.Starfile.load(star).get_warp3dctfs(
        tilt_range=0, cache_path=cache, cache_workers=1, **kwargs
    )[2]


def test_shared_cache_tracks_working_directory(tmp_path, monkeypatch):
    star = write_star(tmp_path)
    cache = tmp_path / 'shared.npy'
    keys = []
    for scale in (1, 2):
        folder = tmp_path / str(scale)
        folder.mkdir()
        write_csv(folder / 'p.csv', scale)
        monkeypatch.chdir(folder)
        assert read(star, cache)[0, 0, 8] == scale
        keys.append(json.loads((tmp_path / 'shared.npy.json').read_text())['key'])
    assert keys[0] != keys[1]


def test_explicit_datadir_remains_a_prefix(tmp_path):
    # Some exports start their paths with a slash even when staged under --datadir.
    star = write_star(tmp_path, ('/ctfs/p',))
    cache = tmp_path / 'shared.npy'
    for scale in (1, 2):
        folder = tmp_path / str(scale)
        (folder / 'ctfs').mkdir(parents=True)
        write_csv(folder / 'ctfs/p.csv', scale)
        assert read(star, cache, datadir=folder)[0, 0, 8] == scale


def test_copied_sidecar_and_star_directory_fallback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / 'source'
    source.mkdir()
    star = write_star(source)
    mrc.write(str(source / 'vol.mrc'), np.ones((4, 4, 4), dtype=np.float32))
    write_csv(source / 'p.csv', 1)
    dataset.load_warp_subtomos(str(star), datadir=str(source), tilt_range=0)
    copy = shutil.copytree(source, tmp_path / 'copy')
    write_csv(copy / 'p.csv', 2)
    _, params, _, _ = dataset.load_warp_subtomos(str(copy / star.name), tilt_range=0)
    assert params[0, 0, 8] == 2
    meta = json.loads(next(copy.glob('*.npy.json')).read_text())
    assert meta['star_path'] == str((copy / star.name).resolve())
    assert meta['datadir'] == str(copy.resolve())


def test_cache_validates_provenance_order_and_tilts(tmp_path):
    cache = tmp_path / 'shared.npy'
    star = write_star(tmp_path, ('p', 'q'))
    write_csv(tmp_path / 'p.csv', 1)
    write_csv(tmp_path / 'q.csv', 2)

    def scales(**kwargs):
        return read(star, cache, datadir=str(tmp_path), **kwargs)[:, 0, 8].tolist()

    assert scales() == [1, 2]
    write_star(tmp_path, ('q', 'p'))
    assert scales() == [2, 1]
    write_csv(tmp_path / 'p.csv', 3)
    assert scales(tilt_limit=1) == [2, 3]
    meta = tmp_path / 'shared.npy.json'
    for i, field in enumerate(('star_path', 'datadir'), start=4):
        info = json.loads(meta.read_text())
        info.pop(field, None)
        meta.write_text(json.dumps(info))
        write_csv(tmp_path / 'p.csv', i)
        assert scales(tilt_limit=1) == [2, i]


def test_forced_rebuild_once_per_launch(tmp_path, monkeypatch):
    star = write_star(tmp_path)
    cache = tmp_path / 'shared.npy'
    csv = tmp_path / 'p.csv'
    write_csv(csv, 1)

    def load(token=None):
        return read(star, cache, datadir=str(tmp_path), cache_rebuild_id=token)

    original = load()
    write_csv(csv, 2)
    assert load()[0, 0, 8] == 1
    builds = []
    build = starfile._build_warp_ctf_cache

    def counted_build(*args, **kwargs):
        builds.append(1)
        return build(*args, **kwargs)

    monkeypatch.setattr(starfile, '_build_warp_ctf_cache', counted_build)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(load, ['launch1'] * 4))
    assert len(builds) == 1
    assert all(arr[0, 0, 8] == 2 for arr in results)
    assert original[0, 0, 8] == 1
    csv.unlink()
    assert load()[0, 0, 8] == 2
    with pytest.raises(FileNotFoundError):
        load('launch2')
    assert load()[0, 0, 8] == 2


def test_cache_disabled(tmp_path):
    star = write_star(tmp_path)
    mrc.write(str(tmp_path / 'vol.mrc'), np.ones((4, 4, 4), dtype=np.float32))
    write_csv(tmp_path / 'p.csv', 1)
    options = dict(datadir=str(tmp_path), ctf_cache='none', tilt_range=0)
    assert dataset.load_warp_subtomos(str(star), **options)[1][0][0, 8] == 1
    with pytest.raises(ValueError, match='--ctf-cache none'):
        dataset.load_warp_subtomos(str(star), ctf_cache_rebuild_id='launch', **options)
    assert not list(tmp_path.glob('*.npy*'))


def test_training_cache_flags():
    from cryodrgn.commands import train_tomo, train_tomo_dist, train_tomo_hvd

    for cmd in (train_tomo, train_tomo_dist, train_tomo_hvd):
        parser = cmd.add_args(argparse.ArgumentParser())
        args = ['particles.star', '-o', '.', '--poses', 'poses.pkl', '--split', 'split.pkl', '--warp']
        assert not parser.parse_args(args).rebuild_ctf_cache
        assert parser.parse_args(args + ['--rebuild-ctf-cache']).rebuild_ctf_cache
