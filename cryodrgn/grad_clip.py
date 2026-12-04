"""Online percentile clipping of the gradients consumed by the tomo optimizer."""

from collections import deque
import math

import numpy as np
import torch

from . import utils


def add_online_grad_clip_args(parser):
    parser.add_argument('--grad-clip-quantile', type=float, metavar='Q',
                        help='Enable online clipping at historical quantile Q in (0, 1]. '
                             'Lower values clip more strongly. Default 0.995 when enabled.')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--online-grad-clip', action='store_true', default=None,
                       help='Clip the global gradient norm to the rolling gradient norm percentile '
                            'after 1024 warmup updates. Off on new runs, inherited on resume.')
    group.add_argument('--no-online-grad-clip', dest='online_grad_clip', action='store_false',
                       help='Disable online gradient clipping when resuming.')


class OnlineGradClip:
    def __init__(self, quantile=0.995):
        if not 0 < quantile <= 1:
            raise ValueError("--grad-clip-quantile must be in (0, 1]")
        self.quantile = quantile
        self.history = deque(maxlen=2048)
        self.updates = 0
        self.limit = math.inf
        self._logged_clip = False

    @classmethod
    def restore(cls, enabled, state, quantile=None):
        if enabled is False and quantile is not None:
            raise ValueError("--grad-clip-quantile conflicts with --no-online-grad-clip")
        if enabled is False or (enabled is None and state is None and quantile is None):
            return None
        saved_quantile = state.get('quantile', 0.995) if state is not None else 0.995
        clipper = cls(saved_quantile if quantile is None else quantile)
        if state is not None:
            clipper.history.extend(state['history'])
            clipper.updates = state['updates']
            clipper.limit = state['limit']
            if clipper.quantile != saved_quantile and len(clipper.history) >= 1024:
                clipper.limit = float(np.quantile(clipper.history, clipper.quantile))
        return clipper

    def state_dict(self):
        return dict(history=list(self.history), updates=self.updates, limit=self.limit,
                    quantile=self.quantile)

    def clip(self, optimizer, *, log_update=True):
        if len(self.history) >= 1024 and self.updates % 32 == 0:
            self.limit = float(np.quantile(self.history, self.quantile))

        params = [p for group in optimizer.param_groups for p in group['params']]
        norm = torch.nn.utils.clip_grad_norm_(params, self.limit, error_if_nonfinite=True).item()
        self.history.append(norm)
        self.updates += 1
        if self.updates % 100 == 1:
            self._logged_clip = False
        clipped = norm > self.limit
        if log_update and (self.updates % 100 == 0 or (clipped and not self._logged_clip)):
            self._logged_clip |= clipped
            scale = min(1., self.limit / (norm + 1e-6))
            utils.log(f'optimizer_update={self.updates} grad_norm={norm:.6g} '
                      f'clip_limit={self.limit:.6g} grad_scale={scale:.6g}')
