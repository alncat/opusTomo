import argparse
import importlib
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cryodrgn.grad_clip import OnlineGradClip


def test_rolling_percentile_and_resume():
    p = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
    opt = torch.optim.SGD([p], lr=1)
    clipper = OnlineGradClip.restore(True, None)
    observed = []
    expected_limit = float("inf")
    for update in range(2081):
        if update >= 1024 and update % 32 == 0:
            expected_limit = np.quantile(observed[-2048:], .995)
        raw = float(update + 1)
        if update == 1024:
            raw = 10000.
        p.grad = torch.full_like(p, raw)
        clipper.clip(opt, log_update=False)
        assert clipper.limit == expected_limit
        observed.append(raw)
        if update < 1024:
            assert clipper.limit == float('inf')
            assert p.grad.item() == raw
        if update == 1024:
            assert p.grad.item() == pytest.approx(clipper.limit)
            assert clipper.history[-1] == raw
        if update == 1030:
            # A resume between threshold refreshes must preserve the active limit and cadence.
            resumed = OnlineGradClip.restore(None, clipper.state_dict())
        if update > 1030:
            expected = p.grad.item()
            p.grad.fill_(raw)
            resumed.clip(opt, log_update=False)
            assert p.grad.item() == expected
    assert len(clipper.history) == 2048
    assert resumed.state_dict() == clipper.state_dict()
    assert OnlineGradClip.restore(False, clipper.state_dict()) is None
    assert OnlineGradClip.restore(None, None) is None


def test_rate_limited_logging(monkeypatch):
    messages = []
    monkeypatch.setattr('cryodrgn.grad_clip.utils.log', messages.append)
    p = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.SGD([p], lr=1.)
    clipper = OnlineGradClip()
    clipper.limit = 1.
    for step in range(1, 202):
        p.grad = torch.full_like(p, 10. if step >= 90 else 0.5)
        clipper.clip(opt, log_update=step != 201)
    assert [msg.split()[0] for msg in messages] == [
        'optimizer_update=90', 'optimizer_update=100',
        'optimizer_update=101', 'optimizer_update=200',
    ]
    assert clipper.updates == 201


def test_quantile_override_with_legacy_and_new_checkpoints():
    state = dict(history=list(range(1024)), limit=1018., updates=1030)
    inherited = OnlineGradClip.restore(None, state)
    assert inherited.quantile == .995
    assert inherited.limit == 1018.
    clipper = OnlineGradClip.restore(None, state, .99)
    assert clipper.limit == pytest.approx(1023 * .99)
    assert OnlineGradClip.restore(True, clipper.state_dict()).quantile == .99
    assert OnlineGradClip.restore(None, None, .999).quantile == .999
    assert OnlineGradClip.restore(None, None, 1.).quantile == 1.
    with pytest.raises(ValueError, match='conflicts'):
        OnlineGradClip.restore(False, state, .99)
    for value in (0., -1., 1.1, float('nan'), float('inf')):
        with pytest.raises(ValueError, match='grad-clip-quantile'):
            OnlineGradClip.restore(None, None, value)


def test_nonfinite_norm_does_not_enter_history():
    p = torch.nn.Parameter(torch.ones(1))
    p.grad = torch.full_like(p, float('nan'))
    clipper = OnlineGradClip()
    with pytest.raises(RuntimeError, match='non-finite'):
        clipper.clip(torch.optim.SGD([p], lr=1))
    assert clipper.updates == len(clipper.history) == 0


@pytest.mark.parametrize('name', ['train_tomo', 'train_tomo_dist', 'train_tomo_hvd'])
def test_accumulated_update_and_checkpoint(name, monkeypatch, tmp_path):
    trainer = importlib.import_module('cryodrgn.commands.' + name)
    parser = trainer.add_args(argparse.ArgumentParser())
    argv = ['particles.star', '--poses', 'poses.pkl', '-o', '.', '--split', 'split.pkl']
    assert parser.parse_args(argv).online_grad_clip is None
    assert parser.parse_args(argv + ['--no-online-grad-clip']).online_grad_clip is False
    args = parser.parse_args(argv + ['--online-grad-clip', '--grad-clip-quantile', '0.99', '--zdim', '2'])
    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(1, 1, bias=False)
    model.decoder = torch.nn.Linear(1, 1, bias=False)
    model.max_logstd = None
    model.image_center = 'grid'
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    opt = torch.optim.SGD(model.parameters(), lr=1.)
    clipper = OnlineGradClip.restore(args.online_grad_clip, None, args.grad_clip_quantile)
    assert clipper.quantile == .99
    clipper.history.extend([5.] * 1024)
    clipper.updates = 1024
    zero = torch.tensor(0.)
    batch_outputs = [None] * 13
    batch_outputs[5] = {'l2': zero, 'tvl2': zero}
    events = []
    if name.endswith('hvd'):
        batch_outputs.append(zero)
        monkeypatch.setattr(trainer, 'hvd', SimpleNamespace(rank=lambda: 0), raising=False)
        monkeypatch.setattr(opt, 'synchronize', lambda: events.append('synchronize'), raising=False)

        @contextmanager
        def skip_synchronize():
            events.append('step')
            # Entering the step context must happen after clipping synchronized gradients.
            assert model.encoder.weight.grad.item() == pytest.approx(3.)
            yield

        monkeypatch.setattr(opt, 'skip_synchronize', skip_synchronize, raising=False)
    monkeypatch.setattr(trainer, 'run_batch', lambda *a, **kw: batch_outputs)

    def loss_function(*a, **kw):
        loss = (3 * model.encoder.weight + 4 * model.decoder.weight).sum()
        return (loss,) + (zero,) * 8

    monkeypatch.setattr(trainer, 'loss_function', loss_function)
    inputs = (model, None, None, None, None, None, opt, 1.)
    trainer.train_batch(*inputs, args=args, update_params=False, grad_clipper=clipper)
    assert clipper.updates == 1024
    trainer.train_batch(*inputs, args=args, grad_clipper=clipper)
    assert clipper.history[-1] == 10.
    assert clipper.updates == 1025
    assert model.encoder.weight.item() == pytest.approx(-3.)
    assert model.decoder.weight.item() == pytest.approx(-4.)
    if name.endswith('hvd'):
        assert events == ['synchronize', 'step']
    trainer.train_batch(*inputs, args=args, backward=False, update_params=False, grad_clipper=clipper)
    assert clipper.updates == 1025
    trainer.save_checkpoint(model, opt, model.encoder, None, 0, None, None,
                            tmp_path/'weights.pkl', tmp_path/'z.pkl', grad_clipper=clipper)
    saved = torch.load(tmp_path/'weights.pkl')['online_grad_clip']
    assert OnlineGradClip.restore(None, saved).state_dict() == clipper.state_dict()
