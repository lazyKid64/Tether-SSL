"""
NOTE: exploratory prototype, kept for the record only. It is not used by the final
method (models/tether_v3.py, models/tether_v4.py) or by any reported result; see
README §2 for why this learned feature-transform approach was abandoned.

Tether-SSL v2: a learned, gated correction on top of zero-shot SigLIP.

    logits_i = z0_i + gate_i * correction_i

  z0_i         zero-shot SigLIP logits  s * <x_i, t_c>  (text prototypes as given)
  correction_i class-centred scores from in-context label propagation over a
               graph of text anchors, labelled shots and unlabelled queries
  gate_i       sigmoid(MLP(per-query, class-free statistics)) in [0, 1], starting
               at 0.5; with the correction scale at 0 the model is exactly zero-shot

Why (from Phase 1): SigLIP is already 94-97% on object/pet/food datasets, where
every fixed transductive method slightly hurts, while texture/satellite/flower
datasets gain 3-30 points from context. A learned per-query gate can decide when
context should override the text prior; fixed hyper-parameters cannot.

Pieces
  TF_rep  CrossModalEncoderV2: degree-normalised Gaussian-kernel attention
          (as v1 / the repo's Transformer_RBF) + one head whose kernel is the RAW
          SigLIP cosine with a learned temperature, so fine-grained structure in the
          original features can never be projected away.
  TF_sup  LabelPropagationV2: kernel gradient descent on labels
          pred <- pred + eta_l * K_l (Y0 - pred), keys weighted by confidence:
          text anchors sigma(alpha_txt), shots 1, queries sigma(beta_q) with their
          zero-shot probabilities as starting labels.
  Every class column goes through identical operations -> class-permutation
  equivariant for any weights; no positional encodings -> token-order equivariant.

Ablations: use_prior=False (v1-style, no residual prior), use_text=False
(unimodal: no text anywhere, needs shots), use_text_adapter=False at call time.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ROLE_TEXT, ROLE_LABELED, ROLE_UNLABELED = 0, 1, 2


def _no_autocast(t):
    return torch.autocast(device_type=t.device.type, enabled=False)


class RBFLayerV2(nn.Module):
    """Pre-LN layer: H Gaussian-kernel heads on learned projections + 1 raw-cosine head."""

    def __init__(self, d_model, n_heads, d_head, mlp_ratio=2, gamma_init=10.0,
                 raw_gamma_init=20.0, dropout=0.1):
        super().__init__()
        self.H, self.dh = n_heads, d_head
        self.ln1 = nn.LayerNorm(d_model)
        self.W_z = nn.Linear(d_model, n_heads * d_head, bias=False)     # shared Q = K
        self.W_v = nn.Linear(d_model, (n_heads + 1) * d_head, bias=False)
        self.W_o = nn.Linear((n_heads + 1) * d_head, d_model)
        self.log_gamma = nn.Parameter(torch.full((n_heads,), math.log(gamma_init)))
        self.log_gamma_raw = nn.Parameter(torch.tensor(math.log(raw_gamma_init)))
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, mlp_ratio * d_model), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(mlp_ratio * d_model, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, h, G_raw):
        B, N, _ = h.shape
        H, dh = self.H, self.dh
        x = self.ln1(h)
        z = self.W_z(x).view(B, N, H, dh).transpose(1, 2)
        v = self.W_v(x).view(B, N, H + 1, dh).transpose(1, 2)            # [B,H+1,N,dh]
        with _no_autocast(h):
            z = F.normalize(z.float(), dim=-1)
            sq = (2.0 - 2.0 * z @ z.transpose(-1, -2)).clamp_min(0.0)
            a_learn = torch.softmax(-self.log_gamma.float().exp().view(1, H, 1, 1) * sq, -1)
            a_raw = torch.softmax(self.log_gamma_raw.float().exp() * G_raw, -1).unsqueeze(1)
            attn = torch.cat([a_learn, a_raw], 1)                        # [B,H+1,N,N]
            out = attn @ v.float()
        out = out.transpose(1, 2).reshape(B, N, (H + 1) * dh).to(h.dtype)
        h = h + self.drop(self.W_o(out))
        h = h + self.drop(self.mlp(self.ln2(h)))
        return h, attn


class CrossModalEncoderV2(nn.Module):
    def __init__(self, d_model=256, n_layers=3, n_heads=4, mlp_ratio=2, dropout=0.1):
        super().__init__()
        dh = d_model // n_heads
        self.layers = nn.ModuleList(RBFLayerV2(d_model, n_heads, dh, mlp_ratio, dropout=dropout)
                                    for _ in range(n_layers))
        self.ln_out = nn.LayerNorm(d_model)

    def forward(self, h, G_raw):
        first = None
        for i, layer in enumerate(self.layers):
            h, attn = layer(h, G_raw)
            if i == 0:
                first = attn.mean(1)                                     # head-averaged
        return self.ln_out(h), first


class LabelPropagationV2(nn.Module):
    def __init__(self, d_in, d_key, n_layers=2, tau_init=10.0):
        super().__init__()
        self.ln = nn.LayerNorm(d_in)
        self.W_k = nn.ModuleList(nn.Linear(d_in, d_key, bias=False) for _ in range(n_layers))
        self.log_tau = nn.Parameter(torch.full((n_layers,), math.log(tau_init)))
        self.eta = nn.Parameter(torch.ones(n_layers))

    def forward(self, phi, y0, w0):
        """phi [B,N,d], y0 [B,N,C] starting labels, w0 [B,N] key confidence in (0,1]."""
        x = self.ln(phi)
        with _no_autocast(phi):
            x, y0 = x.float(), y0.float()
            logw = torch.log(w0.float().clamp_min(1e-4)).unsqueeze(1)    # [B,1,N]
            pred = torch.zeros_like(y0)
            for l, W in enumerate(self.W_k):
                q = F.normalize(W(x), dim=-1)
                K = torch.softmax(self.log_tau[l].float().exp() * q @ q.transpose(-1, -2) + logw, -1)
                pred = pred + self.eta[l].float() * (K @ (y0 - pred))
        return pred


class QueryGate(nn.Module):
    """gate_i = sigmoid(MLP(stats_i)) in [0, 1]; stats are class-free scalars.
    The last layer starts at zero, so every gate starts half open (0.5). A bounded,
    per-query gate cannot flip the sign of the correction (an earlier scalar gate that
    started at 0 deadlocked and drifted negative in the smoke test)."""
    N_FEATS = 8

    def __init__(self, hidden=32):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(self.N_FEATS, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    @staticmethod
    def features(p0, pred_q, C, M, U):
        """p0 [B,U,C] zero-shot probs, pred_q [B,U,C] propagated scores."""
        logC = math.log(max(C, 2))
        maxp0 = p0.max(-1).values
        ent0 = -(p0 * torch.log(p0.clamp_min(1e-8))).sum(-1) / logC
        q = torch.softmax(pred_q * 10.0, -1)
        maxq = q.max(-1).values
        agree = (p0.argmax(-1) == pred_q.argmax(-1)).float()
        ep_conf = maxp0.mean(1, keepdim=True).expand_as(maxp0)
        B = p0.shape[0]
        const = torch.tensor([logC / 5.0, (M / max(C, 1)) / 4.0, math.log(max(U, 1)) / 7.0],
                             device=p0.device).view(1, 1, 3).expand(B, p0.shape[1], 3)
        f = torch.stack([maxp0, ent0, maxq, agree, ep_conf], -1)
        return torch.cat([f, const], -1).detach()

    def forward(self, feats):
        return torch.sigmoid(self.mlp(feats).squeeze(-1))                 # [B,U]


class TetherV2(nn.Module):
    """
    forward(text [B,C,D], shots [B,M,D], y_shots [B,M,C], queries [B,U,D], scale)
        -> logits [B,U,C]
    `scale` = SigLIP logit scale used for the zero-shot prior (exp(logit_scale), ~117).
    """

    def __init__(self, D=768, d_model=256, n_heads=4, n_layers_rep=3, phi_dim=64,
                 n_layers_sup=2, mlp_ratio=2, dropout=0.1, adapter_scale=0.1,
                 alpha_init=0.5, beta_init=-1.0, use_text=True, use_prior=True):
        super().__init__()
        self.config = dict(D=D, d_model=d_model, n_heads=n_heads, n_layers_rep=n_layers_rep,
                           phi_dim=phi_dim, n_layers_sup=n_layers_sup, mlp_ratio=mlp_ratio,
                           dropout=dropout, adapter_scale=adapter_scale, alpha_init=alpha_init,
                           beta_init=beta_init, use_text=use_text, use_prior=use_prior)
        if use_prior and not use_text:
            raise ValueError("the zero-shot prior needs text (use_prior=True requires use_text=True)")
        self.use_text, self.use_prior = use_text, use_prior
        self.adapter_scale = adapter_scale
        self.text_adapter = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, D))
        self.input_proj = nn.Linear(D, d_model)
        self.role_emb = nn.Embedding(3, d_model)
        nn.init.normal_(self.role_emb.weight, std=0.01)
        self.feat_drop = nn.Dropout(dropout)
        self.tfrep = CrossModalEncoderV2(d_model, n_layers_rep, n_heads, mlp_ratio, dropout)
        self.phi_head = nn.Linear(d_model, phi_dim)
        self.tfsup = LabelPropagationV2(phi_dim, phi_dim, n_layers_sup)
        self.alpha_txt = nn.Parameter(torch.tensor(float(alpha_init)))
        self.beta_q = nn.Parameter(torch.tensor(float(beta_init)))
        self.log_corr_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.gate = QueryGate()

    # -- convenience ---------------------------------------------------------
    def stats(self):
        return {"sigma_alpha_txt": torch.sigmoid(self.alpha_txt).item(),
                "sigma_beta_q": torch.sigmoid(self.beta_q).item(),
                "corr_scale": self.log_corr_scale.exp().item()}

    def forward(self, text, shots, y_shots, queries, scale=100.0,
                use_text_adapter=True, return_aux=False):
        B, U, _ = queries.shape
        M = shots.shape[1]
        C = y_shots.shape[-1] if text is None else text.shape[1]
        dev = queries.device
        X = queries.float()

        if self.use_prior:
            with _no_autocast(X):                                              # exact fp32 prior
                z0 = float(scale) * X @ text.float().transpose(1, 2)           # [B,U,C]
                p0 = torch.softmax(z0, -1)
        else:
            z0 = torch.zeros(B, U, C, device=dev)
            p0 = torch.full((B, U, C), 1.0 / C, device=dev)

        feats, roles, ys, ws = [], [], [], []
        if self.use_text:
            t = text.float()
            if use_text_adapter:
                t = F.normalize(t + self.adapter_scale * self.text_adapter(t), dim=-1)
            feats.append(t)
            roles.append(torch.full((B, C), ROLE_TEXT, dtype=torch.long, device=dev))
            ys.append(torch.eye(C, device=dev).expand(B, C, C))
            ws.append(torch.sigmoid(self.alpha_txt).expand(B, C))
        if M > 0:
            feats.append(shots.float())
            roles.append(torch.full((B, M), ROLE_LABELED, dtype=torch.long, device=dev))
            ys.append(y_shots.float())
            ws.append(torch.ones(B, M, device=dev))
        if not self.use_text and M == 0:
            raise ValueError("unimodal model needs at least one labelled shot (M > 0)")
        feats.append(X)
        roles.append(torch.full((B, U), ROLE_UNLABELED, dtype=torch.long, device=dev))
        if self.use_prior:
            ys.append(p0.detach())
            ws.append(torch.sigmoid(self.beta_q).expand(B, U))
        else:
            ys.append(torch.zeros(B, U, C, device=dev))
            ws.append(torch.full((B, U), 1e-4, device=dev))

        F_all = torch.cat(feats, 1)                                            # [B,N,D]
        with _no_autocast(F_all):
            G_raw = F_all @ F_all.transpose(1, 2)                              # raw cosines
        h = self.input_proj(self.feat_drop(F_all)) + self.role_emb(torch.cat(roles, 1))
        h, attn = self.tfrep(h, G_raw)
        phi = self.phi_head(h)
        pred = self.tfsup(phi, torch.cat(ys, 1), torch.cat(ws, 1))             # [B,N,C]
        pred_q = pred[:, -U:, :]
        corr = self.log_corr_scale.float().exp() * (pred_q - pred_q.mean(-1, keepdim=True))

        if self.use_prior:
            g = self.gate(QueryGate.features(p0, pred_q, C, M, U))             # [B,U]
            logits = z0 + g.unsqueeze(-1) * corr
        else:
            g = torch.ones(B, U, device=dev)
            logits = corr
        if return_aux:
            return logits, {"attn": attn, "gate": g, "z0": z0, "phi": phi, "corr": corr}
        return logits
