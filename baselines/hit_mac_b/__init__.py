"""HiT-MAC coordinator on the MATE environment (ray-free, top-level package).

A clean rewrite of the HiT-MAC high-level *coordinator* (attention encoder +
per-(camera, target) binary selection + Shapley-value critic, trained with
n-step actor-critic) so that it can be benchmarked *fairly* against the other
MATE camera algorithms.

It is a top-level package (not under ``examples/``) on purpose: importing
anything under ``examples`` pulls in RLlib/Ray via ``examples.utils``, whereas
this integration depends only on ``mate`` + ``torch``. The fairness-critical
low-level executor is vendored verbatim from ``examples/hrl/wrappers.py``
(see ``executor.py``).

See ``README.md`` for the design rationale and fairness checklist.
"""

# Apply dependency compatibility shims (e.g. gym 0.23.1 RNG deepcopy) before
# anything touches mate / gym.
from hit_mac_b import compat as _compat  # noqa: F401  (import for side effect)

from hit_mac_b.config import HitMACConfig, make_env
from hit_mac_b.envs import MATECoordinatorEnv
from hit_mac_b.models import HitMACCoordinator
from hit_mac_b.observations import CoordinatorObservationBuilder, ObservationFeatureConfig


__all__ = [
    'HitMACConfig',
    'make_env',
    'MATECoordinatorEnv',
    'HitMACCoordinator',
    'CoordinatorObservationBuilder',
    'ObservationFeatureConfig',
]
