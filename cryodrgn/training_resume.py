"""Optimizer and epoch-boundary learning rate restoration for tomo training."""


def _load_optimizer(optimizer, checkpoint, key):
    state = checkpoint.get(key)
    if state is None:
        raise ValueError(f"Checkpoint lacks {key}. Use --reset-optimizer to start fresh.")
    try:
        optimizer.load_state_dict(state)
    except ValueError as exc:
        raise ValueError(f"Incompatible {key}. Use --reset-optimizer to start fresh.") from exc

    # PyTorch checks group lengths on load but can accept wrong-shaped Adam moments.
    for parameter, moments in optimizer.state.items():
        for name in ('exp_avg', 'exp_avg_sq'):
            if name in moments and moments[name].shape != parameter.shape:
                raise ValueError(f"Incompatible {key} {name} shape. Use --reset-optimizer to start fresh.")


def restore_training_optimizers(checkpoint, optimizer, scheduler, pose_optimizer=None):
    _load_optimizer(optimizer, checkpoint, 'optimizer_state_dict')
    if pose_optimizer is not None:
        _load_optimizer(pose_optimizer, checkpoint, 'pose_optimizer_state_dict')

    state = checkpoint.get('lr_scheduler_state_dict')
    if state is None:
        # Legacy checkpoints were written immediately BEFORE the epoch's StepLR(1) decay.
        # Start from the actual saved rate, including after an earlier warm restart.
        for group in optimizer.param_groups:
            group['lr'] *= scheduler.gamma
        next_epoch = checkpoint['epoch'] + 1
        state = dict(scheduler.state_dict(), last_epoch=next_epoch, _step_count=next_epoch + 1,
                     base_lrs=[group['initial_lr'] for group in optimizer.param_groups],
                     _last_lr=[group['lr'] for group in optimizer.param_groups])
    scheduler.load_state_dict(state)
