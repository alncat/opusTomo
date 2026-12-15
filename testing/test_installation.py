"""Exercise the installed command wrappers outside the source checkout."""

import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from cryodrgn import analysis, utils

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    root = tmp_path_factory.mktemp("installed package")
    src = root / "source"
    src.mkdir()
    for name in ("setup.py", "pyproject.toml", "README.md", "MANIFEST.in"):
        shutil.copy(ROOT / name, src)
    for name in ("cryodrgn", "analysis_scripts"):
        shutil.copytree(ROOT / name, src / name, ignore=shutil.ignore_patterns("__pycache__"))
    target = root / "site"
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index",
                    "--no-build-isolation", "--target", str(target), "."], cwd=src, check=True)
    return target


def test_package_contents(installed):
    from importlib.metadata import distributions

    dist, = distributions(path=[str(installed)])
    assert dist.metadata["Requires-Python"] == ">=3.9"
    assert any(req.startswith("torch") for req in dist.requires)
    for name in ("utils", "testing", "analysis_scripts"):
        assert not (installed / name).exists()
    for pattern in ("cryodrgn/*.json", "cryodrgn/templates/*.ipynb", "analysis_scripts/*.sh"):
        for src in ROOT.glob(pattern):
            base = installed / "cryodrgn" if src.suffix == ".sh" else installed
            assert (base / src.relative_to(ROOT)).read_bytes() == src.read_bytes()


def test_wrapper_uses_own_python_and_reports_errors(installed, tmp_path):
    # No activated environment. An unrelated python or dsd on PATH must not run.
    env = dict(os.environ, PYTHONPATH=str(installed), PATH="/usr/bin:/bin")
    dsdsh = installed / "bin/dsdsh"
    result = subprocess.run([dsdsh, "eval_vol", ".", "1", "dpc", "1", "2.2",
                             "--kmeans", "16", "--dfk", "2"], env=env, cwd=tmp_path,
                            capture_output=True, text=True)
    assert result.returncode == 1
    assert "z_pc.txt is missing" in result.stderr
    star = tmp_path / "particles with spaces.star"
    result = subprocess.run([dsdsh, "prepare", star, "64", "5"], env=env, cwd=tmp_path,
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert str(star) in result.stderr
    assert "command not found" not in result.stderr


def test_volume_command(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(subprocess, "check_call", lambda cmd, env: calls.append((cmd, env)))
    weights = tmp_path / "model weights.pkl"
    analysis.gen_volumes(weights, "config.pkl", "z.txt", tmp_path, cuda=0, flip=True)
    (cmd, env), = calls
    assert cmd == [sys.executable, "-m", "cryodrgn.commands.eval_vol", "--load", weights,
                   "--config", "config.pkl", "--zfile", "z.txt", "-o", tmp_path, "--flip"]
    assert env["CUDA_VISIBLE_DEVICES"] == "0"


@pytest.mark.parametrize("legacy", [False, True])
def test_visualization_latents(tmp_path, legacy):
    notebook = ROOT / "cryodrgn/templates/cryoDRGN_viz_template.ipynb"
    cells = json.loads(notebook.read_text())["cells"]
    code = next("".join(c["source"]) for c in cells if c["source"][:1] == ["# Load z\n"])
    expected = np.arange(12).reshape(4, 3)
    path = tmp_path / "z.3.pkl"
    if legacy:
        with path.open("wb") as f:
            pickle.dump(expected, f)
            pickle.dump(-expected, f)
    else:
        torch.save({"mu": torch.from_numpy(expected), "nn": None}, path)
    ns = dict(WORKDIR=tmp_path, EPOCH=3, utils=utils, analysis=analysis, pickle=pickle)
    exec(code, ns)
    np.testing.assert_array_equal(ns["z"], expected)
