import argparse
import importlib

import pytest
import torch

from cryodrgn.training_resume import restore_training_optimizers


def setup_training(lr):
    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(2, 2)
    model.decoder = torch.nn.Linear(2, 1)
    model.image_center = 'grid'
    model.max_logstd = None
    pose = torch.nn.Embedding(3, 2, sparse=True)
    optim = torch.optim.AdamW(model.parameters(), lr=lr)
    pose_optim = torch.optim.SparseAdam(pose.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optim, 1, gamma=.98)
    return model, pose, optim, pose_optim, scheduler


def step(model, pose, optim, pose_optim):
    optim.zero_grad()
    pose_optim.zero_grad()
    model.decoder(model.encoder(pose(torch.tensor([1])))).sum().backward()
    optim.step()
    pose_optim.step()


@pytest.mark.parametrize('trainer_name', ['train_tomo', 'train_tomo_dist', 'train_tomo_hvd'])
@pytest.mark.parametrize('legacy', [False, True])
def test_next_optimizer_update(tmp_path, trainer_name, legacy):
    trainer = importlib.import_module('cryodrgn.commands.' + trainer_name)
    parser = trainer.add_args(argparse.ArgumentParser())
    argv = ['particles.star', '--poses', 'pose.pkl', '--split', 'split.pkl', '-o', '.',
            '--load', 'weights.2.pkl']
    assert not parser.parse_args(argv).reset_optimizer
    assert parser.parse_args(argv + ['--reset-optimizer']).reset_optimizer

    model, pose, optim, pose_optim, scheduler = setup_training(.01)
    for epoch in range(3):
        step(model, pose, optim, pose_optim)
        if epoch < 2 or not legacy:
            scheduler.step()
    weights = tmp_path / 'weights.2.pkl'
    trainer.save_checkpoint(model, optim, pose, pose_optim, 2, None, None,
                            weights, tmp_path / 'z.2.pkl', lr_scheduler=scheduler)
    saved = torch.load(weights, map_location='cpu')
    if legacy:
        del saved['lr_scheduler_state_dict']
        scheduler.step()

    new_model, new_pose, new_opt, new_pose_opt, new_sched = setup_training(.5)
    new_model.load_state_dict(saved['model_state_dict'])
    new_pose.load_state_dict(saved['pose_state_dict'])
    restore_training_optimizers(saved, new_opt, new_sched, new_pose_opt)
    assert new_sched.state_dict() == scheduler.state_dict()
    assert new_opt.param_groups[0]['lr'] == optim.param_groups[0]['lr']
    step(model, pose, optim, pose_optim)
    step(new_model, new_pose, new_opt, new_pose_opt)
    for actual, expected in zip(new_model.parameters(), model.parameters()):
        assert torch.equal(actual, expected)
    assert torch.equal(new_pose.weight, pose.weight)
    new_sched.step()
    scheduler.step()
    assert new_sched.get_last_lr() == scheduler.get_last_lr()
