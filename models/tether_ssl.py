"""
NOTE: exploratory prototype, kept for the record only. It is not used by the final
method (models/tether_v3.py, models/tether_v4.py) or by any reported result; see
README §2 for why this learned feature-transform approach was abandoned.

Tether-SSL: Language-Anchored In-Context Semi-Supervised Learning.

Two-stage design following IC-SSL (Fan et al., ICLR 2026):

  TF_rep  (CrossModalRBFEncoder)
      Unsupervised manifold encoder. Each layer uses the same Gaussian (RBF)
      kernel as the repo's Transformer_RBF,  w_ij = exp(-gamma * ||z_i - z_j||^2),
      but on L2-normalised projections and degree-normalised (row-softmax), i.e.
      every layer applies the random-walk operator D^-1 W of an affinity graph
      built over ALL tokens: text anchors, labelled shots and unlabelled queries.
      That shared graph is the "tether": text anchors and images can attend to
      each other from the first layer.

  TF_sup  (InContextLabelPropagation)
      In-context classifier. Runs a few steps of kernel (functional) gradient
      descent on the context labels:
          pred <- pred + eta_l * K_l (Y_ctx - pred_ctx)
      where K_l is a normalised kernel from the context tokens to every token.
      Every class column is processed by identical operations, so the model is
      class-permutation equivariant for ANY parameter values (not just at init).

Why not call Transformer_RBF / InContextClassifier directly (they are kept
untouched in models/ for the original experiments)?
  * Transformer_RBF assumes a fixed node count, sums attention without
    normalisation, and its spectral branch (Z_phi) is a fixed point at zero when
    initialised without position-dependent masks -- which we need to remove for
    equivariance. Fed with role embeddings, text<->image attention was ~1e-115.
  * InContextClassifier uses a fixed n_categories and unconstrained learnable
    label matrices (embedding_matrix, P, W_V), which break class-permutation
    equivariance once trained.

Optional spectral auxiliary loss (spectral_subspace_loss): trains the first
`spectral_k` dims of TF_rep's output to span the bottom eigenvectors of the
normalised graph Laplacian of the episode's image features, which is what the
original repo's stage-1 pretraining supervises.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ROLE_TEXT, ROLE_LABELED, ROLE_UNLABELED = 0, 1, 2


def _no_autocast(t: torch.Tensor):
    """Context manager that runs numerically sensitive code in fp32."""
    return torch.autocast(device_type=t.device.type, enabled=False)


# --------------------------------------------------------------------------- #
# TF_rep: cross-modal RBF encoder
# --------------------------------------------------------------------------- #
class RBFAttentionLayer(nn.Module):
    """One pre-LN encoder layer with degree-normalised Gaussian-kernel attention.

    Queries and keys share one projection, so the affinity matrix W is
    symmetric (a proper graph); row-normalisation turns it into D^-1 W.
    For unit vectors ||z_i - z_j||^2 = 2 - 2 cos(z_i, z_j).
    """

    def __init__(self, d_model, n_heads, d_head, mlp_ratio=2, gamma_init=10.0):
        super().__init__()
        self.n_heads, self.d_head = n_heads, d_head
        self.ln1 = nn.LayerNorm(d_model)
        self.W_z = nn.Linear(d_model, n_heads * d_head, bias=False)  # shared Q = K
        self.W_v = nn.Linear(d_model, n_heads * d_head, bias=False)
        self.W_o = nn.Linear(n_heads * d_head, d_model)
        self.log_gamma = nn.Parameter(torch.full((n_heads,), math.log(gamma_init)))
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_ratio * d_model), nn.GELU(),
            nn.Linear(mlp_ratio * d_model, d_model))

    def forward(self, h):
        B, N, _ = h.shape
        H, dh = self.n_heads, self.d_head
        x = self.ln1(h)
        z = self.W_z(x).view(B, N, H, dh).transpose(1, 2)            # [B,H,N,dh]
        v = self.W_v(x).view(B, N, H, dh).transpose(1, 2)            # [B,H,N,dh]
        with _no_autocast(h):
            z = F.normalize(z.float(), dim=-1)
            sqdist = (2.0 - 2.0 * z @ z.transpose(-1, -2)).clamp_min(0.0)
            gamma = self.log_gamma.float().exp().view(1, H, 1, 1)
            attn = torch.softmax(-gamma * sqdist, dim=-1)            # D^-1 W
            out = attn @ v.float()                                   # [B,H,N,dh]
        out = out.transpose(1, 2).reshape(B, N, H * dh).to(h.dtype)
        h = h + self.W_o(out)
        h = h + self.mlp(self.ln2(h))
        return h, attn


class CrossModalRBFEncoder(nn.Module):
    """TF_rep. Permutation-equivariant over tokens (no positional encodings)."""

    def __init__(self, d_model=256, n_layers=3, n_heads=4, mlp_ratio=2, gamma_init=10.0):
        super().__init__()
        d_head = d_model // n_heads
        self.layers = nn.ModuleList(
            RBFAttentionLayer(d_model, n_heads, d_head, mlp_ratio, gamma_init)
            for _ in range(n_layers))
        self.ln_out = nn.LayerNorm(d_model)

    def forward(self, h):
        first_attn = None
        for i, layer in enumerate(self.layers):
            h, attn = layer(h)
            if i == 0:
                first_attn = attn.mean(dim=1)                        # [B,N,N] head-avg
        return self.ln_out(h), first_attn


# --------------------------------------------------------------------------- #
# TF_sup: class-equivariant in-context label propagation
# --------------------------------------------------------------------------- #
class InContextLabelPropagation(nn.Module):
    def __init__(self, d_in, d_key, n_layers=2, tau_init=10.0):
        super().__init__()
        self.ln = nn.LayerNorm(d_in)
        self.W_k = nn.ModuleList(nn.Linear(d_in, d_key, bias=False) for _ in range(n_layers))
        self.log_tau = nn.Parameter(torch.full((n_layers,), math.log(tau_init)))
        self.eta = nn.Parameter(torch.ones(n_layers))

    def forward(self, phi, y_ctx, ctx_mask):
        """
        phi      [B, N, d_in]   token representations from TF_rep
        y_ctx    [B, N, C]      context labels (zeros on unlabelled rows)
        ctx_mask [B, N] bool    True for tokens that carry a label
        returns  [B, N, C]      predicted label scores for every token
        """
        x = self.ln(phi)
        with _no_autocast(phi):
            x = x.float()
            y_ctx = y_ctx.float()
            m = ctx_mask.unsqueeze(-1).float()                       # [B,N,1]
            pred = torch.zeros_like(y_ctx)
            neg = torch.finfo(torch.float32).min
            for l, W in enumerate(self.W_k):
                q = F.normalize(W(x), dim=-1)                        # [B,N,d] fp32
                s = self.log_tau[l].float().exp() * (q @ q.transpose(-1, -2))
                s = s.masked_fill(~ctx_mask.unsqueeze(1), neg)       # attend to context only
                K = torch.softmax(s, dim=-1)                         # [B,N,N]
                resid = (y_ctx - pred) * m                           # residual on context
                pred = pred + self.eta[l].float() * (K @ resid)
        return pred


# --------------------------------------------------------------------------- #
# Spectral auxiliary loss
# --------------------------------------------------------------------------- #
def spectral_subspace_loss(phi_sub, feats, k):
    """
    phi_sub [B, N, k]  first k dims of TF_rep output for the image tokens
    feats   [B, N, D]  L2-normalised SigLIP image features of the same tokens

    Target: the k smallest eigenvectors V of L_sym = I - D^-1/2 W D^-1/2 for a
    Gaussian affinity W on `feats` (median-heuristic bandwidth).
    Loss = 1 - ||Q^T V||_F^2 / k with Q = orthonormal basis of phi_sub.
    Invariant to sign flips / rotations inside the eigenspace. 0 = perfect.
    """
    with _no_autocast(phi_sub):
        with torch.no_grad():
            X = feats.float()
            d2 = (2.0 - 2.0 * X @ X.transpose(-1, -2)).clamp_min(0.0)
            sigma2 = d2.flatten(1).median(dim=1).values.clamp_min(1e-6)
            W = torch.exp(-d2 / sigma2.view(-1, 1, 1))
            W = W - torch.diag_embed(torch.diagonal(W, dim1=-2, dim2=-1))
            dinv = W.sum(-1).clamp_min(1e-8).rsqrt()
            N = W.shape[-1]
            L = torch.eye(N, device=W.device) - dinv.unsqueeze(-1) * W * dinv.unsqueeze(-2)
            _, evecs = torch.linalg.eigh(L)                          # ascending
            V = evecs[..., :k]
        Q, _ = torch.linalg.qr(phi_sub.float())
        overlap = (Q.transpose(-1, -2) @ V).pow(2).sum(dim=(-1, -2)) / k
    return (1.0 - overlap).mean()


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #
class TetherSSL(nn.Module):
    """
    Inputs
        text_proto    [B, C, D]  L2-normalised SigLIP text prototypes
        img_labeled   [B, M, D]  labelled support images (M may be 0)
        y_labeled     [B, M, C]  one-hot support labels
        img_unlabeled [B, U, D]  unlabelled queries
    Output
        logits        [B, U, C]
    C may differ between calls; nothing is tied to a fixed class count.
    With use_text=False the model is the controlled unimodal baseline
    (text anchors removed entirely; needs M > 0).
    """

    def __init__(self, D=768, d_model=256, n_heads=4, n_layers_rep=3, phi_dim=64,
                 n_layers_sup=2, mlp_ratio=2, gamma_init=10.0, adapter_scale=0.1,
                 alpha_init=0.5, use_text=True, device=None):
        super().__init__()
        self.config = dict(D=D, d_model=d_model, n_heads=n_heads,
                           n_layers_rep=n_layers_rep, phi_dim=phi_dim,
                           n_layers_sup=n_layers_sup, mlp_ratio=mlp_ratio,
                           gamma_init=gamma_init, adapter_scale=adapter_scale,
                           alpha_init=alpha_init, use_text=use_text)
        self.use_text = use_text
        self.adapter_scale = adapter_scale

        # Modality alignment: residual MLP on text prototypes.
        self.text_adapter = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, D))

        # Shared projection + small role embedding (0 text, 1 labelled, 2 unlabelled).
        # Projected content has ~0.02 per-dim scale; a 0.01-std role embedding keeps
        # role offsets smaller than content differences, so the RBF kernel is not
        # dominated by token role at initialisation (the old N(0,1) init made
        # text<->image attention ~1e-115). The model can still learn to grow it.
        self.input_proj = nn.Linear(D, d_model)
        self.role_emb = nn.Embedding(3, d_model)
        nn.init.normal_(self.role_emb.weight, std=0.01)

        self.tfrep = CrossModalRBFEncoder(d_model, n_layers_rep, n_heads, mlp_ratio, gamma_init)
        self.phi_head = nn.Linear(d_model, phi_dim)
        self.tfsup = InContextLabelPropagation(phi_dim, phi_dim, n_layers_sup)

        self.alpha_txt = nn.Parameter(torch.tensor(float(alpha_init)))
        self.log_logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

        if device is not None:
            self.to(device)

    def text_confidence(self):
        return torch.sigmoid(self.alpha_txt).item()

    def forward(self, text_proto, img_labeled, y_labeled, img_unlabeled,
                use_text_adapter=True, return_attn=False, return_aux=False):
        B, U, _ = img_unlabeled.shape
        M = img_labeled.shape[1]
        C = text_proto.shape[1] if text_proto is not None else y_labeled.shape[-1]
        dev = img_unlabeled.device

        feats, roles, ys, ctx = [], [], [], []
        if self.use_text:
            t = text_proto.float()
            if use_text_adapter:
                t = F.normalize(t + self.adapter_scale * self.text_adapter(t), dim=-1)
            feats.append(t)
            roles.append(torch.full((B, C), ROLE_TEXT, dtype=torch.long, device=dev))
            eye = torch.eye(C, device=dev).unsqueeze(0).expand(B, C, C)
            ys.append(torch.sigmoid(self.alpha_txt) * eye)
            ctx.append(torch.ones(B, C, dtype=torch.bool, device=dev))
        if M > 0:
            feats.append(img_labeled.float())
            roles.append(torch.full((B, M), ROLE_LABELED, dtype=torch.long, device=dev))
            ys.append(y_labeled.float())
            ctx.append(torch.ones(B, M, dtype=torch.bool, device=dev))
        if not ctx:
            raise ValueError("Unimodal model needs at least one labelled shot (M > 0).")
        feats.append(img_unlabeled.float())
        roles.append(torch.full((B, U), ROLE_UNLABELED, dtype=torch.long, device=dev))
        ys.append(torch.zeros(B, U, C, device=dev))
        ctx.append(torch.zeros(B, U, dtype=torch.bool, device=dev))

        feats = torch.cat(feats, 1)                                  # [B,N,D]
        h = self.input_proj(feats) + self.role_emb(torch.cat(roles, 1))
        h, attn = self.tfrep(h)                                      # [B,N,d_model]
        phi = self.phi_head(h)                                       # [B,N,phi_dim]
        pred = self.tfsup(phi, torch.cat(ys, 1), torch.cat(ctx, 1))  # [B,N,C]
        logits = self.log_logit_scale.float().exp() * pred[:, -U:, :]

        if return_aux:
            n_txt = C if self.use_text else 0
            return logits, dict(attn=attn, phi=phi, n_text=n_txt, n_labeled=M)
        if return_attn:
            return logits, attn
        return logits
