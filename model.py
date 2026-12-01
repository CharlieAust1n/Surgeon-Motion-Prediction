"""
Operator-aware transformer, plus the loss and prediction helpers.

  1. Input embedding of each frame + learned time encoding.
  2. Operator token (one learned vector per training surgeon, or per surgeon+task / trial; see
     TOKEN_PER in config.py) + task embedding. Placed at the
     start of the sequence and used by FiLM layers to scale/shift every encoder layer.
  3. Causal transformer encoder (each frame sees only itself and earlier frames).
  4. Decoder with 30 queries (one per future frame). Outputs per-step increments that are
     summed over time; the output layer starts at zero, so the untrained model = hold baseline.
  5. Gesture head on the last frame (extra training signal only).
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import HISTORY, HORIZON, PREDICT_BATCH, UNLABELED, W_GESTURE, W_OTHER
from dataset import IN_DIM, OUT_DIM, POS_COLS


class FiLM(nn.Module):
    """
    Feature-wise scaling and shifting driven by the condition (operator token and task).
    """
    def __init__(self, cond_dim, d):
        super().__init__()
        self.proj = nn.Linear(cond_dim, 2 * d)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, h, cond):
        """
        Scale and shift every frame's features by amounts computed from the condition.
        """
        gamma, beta = self.proj(cond).unsqueeze(1).chunk(2, dim=-1)
        return h * (1 + gamma) + beta


class OperatorTransformer(nn.Module):
    """
    Builds the model. The number of tokens, tasks, and gestures come from the trainign data.
    The layer size comes from MODEL in config.py and are stored in each checkpoint so the same model
    can be rebuilt for evaluation.
    """

    def __init__(self, n_tokens, n_tasks, n_gestures, d_model, n_heads, n_enc, n_dec, d_token, dropout,
                 use_token=True, use_film=True):
        # Sizes come from config.MODEL; the checkpoint stores them so evaluate.py rebuilds the same model.
        # use_token / use_film switch off the operator token / FiLM layers (ablations, USE_TOKEN / USE_FILM).
        super().__init__()
        self.use_token, self.use_film = use_token, use_film
        d, cond = d_model, 2 * d_token
        self.input_proj = nn.Sequential(nn.Linear(IN_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.time_embed = nn.Parameter(0.02 * torch.randn(1, HISTORY + 1, d))
        self.operator_tokens = nn.Embedding(n_tokens, d_token)
        nn.init.normal_(self.operator_tokens.weight, std=0.1)
        self.task_embed = nn.Embedding(n_tasks, d_token)
        self.token_proj = nn.Linear(cond, d)

        layer = lambda: nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout, "gelu",
                                                   batch_first=True, norm_first=True)
        self.enc_layers = nn.ModuleList([layer() for _ in range(n_enc)])
        self.films = nn.ModuleList([FiLM(cond, d) for _ in range(n_enc)])
        self.enc_norm = nn.LayerNorm(d)
        self.register_buffer("mask", torch.triu(torch.ones(HISTORY + 1, HISTORY + 1, dtype=torch.bool), 1),
                             persistent=False)

        # Queries start from a sinusoidal step code so each knows its future frame
        step = torch.arange(HORIZON)[:, None]
        freq = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        q = torch.zeros(HORIZON, d)
        q[:, 0::2], q[:, 1::2] = torch.sin(step * freq), torch.cos(step * freq)
        self.queries = nn.Parameter(q.unsqueeze(0))
        self.query_cond = nn.Linear(cond, d)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d, n_heads, 4 * d, dropout, "gelu", batch_first=True, norm_first=True), n_dec)
        self.dec_norm = nn.LayerNorm(d)
        self.out_head = nn.Linear(d, OUT_DIM)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)
        self.gesture_head = nn.Linear(d, n_gestures)

    def forward(self, x, task, token):
        """
        Predicts the next 1 second of motion from the last 2 seconds.
        """
        if token.dim() == 1:
            token = token.expand(len(x), -1)
        if not self.use_token:
            # ablation: no operator information
            token = torch.zeros_like(token)
        cond = torch.cat([token, self.task_embed(task)], dim=-1)
        h = torch.cat([self.token_proj(cond).unsqueeze(1), self.input_proj(x)], dim=1) + self.time_embed
        for layer, film in zip(self.enc_layers, self.films):
            h = layer(h, src_mask=self.mask)
            if self.use_film:
                h = film(h, cond)
        memory = self.enc_norm(h)
        q = self.queries + self.query_cond(cond).unsqueeze(1)
        out = self.dec_norm(self.decoder(q, memory))
        forecast = torch.cumsum(self.out_head(out) / math.sqrt(HORIZON), dim=1)
        return forecast, self.gesture_head(memory[:, -1])


def loss_fn(forecast, y, logits, gesture, w_gesture=W_GESTURE):
    """
    Smooth-L1 training loss that is calculated on the predicted position changes.
    Mean squared error is used for rottation and gripper changes.
    Where gesture labels exist, cross-entropy loss is calculated for the current gesture.
    """
    other = [c for c in range(OUT_DIM) if c not in POS_COLS]
    loss = F.smooth_l1_loss(forecast[..., POS_COLS], y[..., POS_COLS]) + \
        W_OTHER * F.mse_loss(forecast[..., other], y[..., other])
    if (gesture != UNLABELED).any():
        loss = loss + w_gesture * F.cross_entropy(logits, gesture, ignore_index=UNLABELED)
    return loss


def group_table(model, token_group):
    """
    One token per group: the mean of that group's trained tokens.
    With one token per group this is just the tokens themselves.
    """
    W = model.operator_tokens.weight
    groups = torch.as_tensor(token_group, device=W.device)
    return torch.stack([W[groups == g].mean(0) for g in range(int(groups.max()) + 1)])


@torch.no_grad()
def predict(model, ds, norm, device, token=None, table=None):
    """
    Predicts the future tool-tip positions (in mm) of every window in the dataset.
    """
    model.eval()
    hist, _ = ds.positions()
    out = []
    for x, _, _, idx, task in torch.utils.data.DataLoader(ds, batch_size=PREDICT_BATCH):
        idx = idx.to(device)
        tok = token if token is not None else (table[idx] if table is not None else model.operator_tokens(idx))
        f, _ = model(x.to(device), task.to(device), tok)
        out.append(f[..., POS_COLS].cpu().numpy() * norm["y_std"][POS_COLS])
    dpos = np.concatenate(out).reshape(len(hist), HORIZON, 2, 3)
    return hist[:, -1:] + dpos


def tip_error(pred, fut):
    """
    Mean tool-tip error (in mm) at each future frame. The distance
    between predicted and true positions is averaged over all windows and both arms.
    """
    return np.linalg.norm(pred - fut, axis=-1).mean(axis=(0, 2))
