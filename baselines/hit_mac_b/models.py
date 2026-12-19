"""HiT-MAC coordinator network, rewritten from the original ``model.py``.

Faithful re-implementation of the ``multi-att-shap`` coordinator:

  * ``EncodeLinear``  -- per (camera, target) pair MLP encoder,
  * ``AttentionLayer`` -- tanh Q/K/V self-attention over all pairs,
  * per-pair ``Discrete(2)`` actor (select / skip each target for each camera),
  * ``ShapleyCritic`` -- the ``AMCValueNet`` marginal-contribution value head.

The forward pass mirrors the original single-sample (no batch) usage: it is
called once per coordinator step and the trainer accumulates an n-step rollout.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = ['HitMACCoordinator']


class AttentionLayer(nn.Module):
    """tanh-gated scaled dot-product self-attention (HiT-MAC ``perception.py``)."""

    def __init__(self, input_dim: int, weight_dim: int) -> None:
        super().__init__()
        self.query = nn.Linear(input_dim, weight_dim)
        self.key = nn.Linear(input_dim, weight_dim)
        self.value = nn.Linear(input_dim, weight_dim)
        self.feature_dim = weight_dim
        for layer in (self.query, self.key, self.value):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.constant_(layer.bias, 0.0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [batch, items, input_dim]
        q = torch.tanh(self.query(x))
        k = torch.tanh(self.key(x))
        v = torch.tanh(self.value(x))
        weights = F.softmax(torch.bmm(q, k.transpose(1, 2)), dim=2)
        z = torch.bmm(weights, v)                # [batch, items, weight_dim]
        global_feature = z.sum(dim=1)            # [batch, weight_dim]
        return z, global_feature


class EncodeLinear(nn.Module):
    """Per-pair feature encoder."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.feature_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class ShapleyCritic(nn.Module):
    """Marginal-contribution value head (HiT-MAC ``AMCValueNet``).

    Treats each (camera, target) feature row as a coalition member. The value is
    the sum over members of the marginal value of adding that member to the
    attention-summarized coalition of preceding members.
    """

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.attention = AttentionLayer(input_dim, input_dim)
        self.critic_linear = nn.Linear(2 * input_dim, 1)
        nn.init.constant_(self.critic_linear.bias, 0.0)
        self.feature_dim = input_dim

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        # feature: [items, input_dim]
        n, feature_dim = feature.shape
        values = []
        empty = torch.zeros(feature_dim, device=feature.device, dtype=feature.dtype)
        values.append(self.critic_linear(torch.cat([empty, feature[0]])))
        for j in range(1, n):
            _, coalition = self.attention(feature[:j].unsqueeze(0))  # [1, input_dim]
            values.append(self.critic_linear(torch.cat([coalition.squeeze(0), feature[j]])))
        value = torch.stack(values).sum()
        return value.reshape(1)


class HitMACCoordinator(nn.Module):
    """The high-level coordinator: obs ``[N_cam, N_tgt, F]`` -> selection + value."""

    def __init__(self, feature_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.encoder = EncodeLinear(feature_dim, hidden_dim)
        self.attention = AttentionLayer(hidden_dim, hidden_dim)
        self.actor = nn.Linear(hidden_dim, 2)
        self.critic = ShapleyCritic(hidden_dim)
        nn.init.constant_(self.actor.bias, 0.0)

    def _features_and_logits(self, obs: torch.Tensor):
        num_cameras, num_targets, feature_dim = obs.shape
        x = obs.reshape(num_cameras * num_targets, feature_dim)
        encoded = self.encoder(x)
        attended, _ = self.attention(encoded.unsqueeze(0))  # [1, items, hidden]
        feature = attended.squeeze(0)                       # [items, hidden]
        logits = self.actor(feature)                        # [items, 2]
        return feature, logits, num_cameras, num_targets

    def forward(self, obs: torch.Tensor):
        feature, logits, num_cameras, num_targets = self._features_and_logits(obs)
        value = self.critic(feature)
        return logits.reshape(num_cameras, num_targets, 2), value

    @staticmethod
    def _distribution(logits: torch.Tensor) -> torch.distributions.Categorical:
        return torch.distributions.Categorical(logits=logits)

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        """Single-step action selection. Returns (action, log_prob, entropy, value).

        ``action`` is a ``[N_cam, N_tgt]`` int tensor of select(1)/skip(0) bits;
        ``log_prob`` and ``entropy`` are summed over all pairs; ``value`` is the
        scalar Shapley value of the joint state.
        """

        feature, logits, num_cameras, num_targets = self._features_and_logits(obs)
        dist = self._distribution(logits)
        action = dist.probs.argmax(dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum()
        entropy = dist.entropy().sum()
        value = self.critic(feature)
        return (
            action.reshape(num_cameras, num_targets),
            log_prob,
            entropy,
            value,
        )

    def value_only(self, obs: torch.Tensor) -> torch.Tensor:
        feature, _, _, _ = self._features_and_logits(obs)
        return self.critic(feature)
