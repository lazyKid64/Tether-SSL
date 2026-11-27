"""
Training-free baselines for zero-/few-shot classification with a frozen VLM,
operating on cached, L2-normalised SigLIP features of ONE episode.

Shapes (single episode, no batch dim):
    X  [U, D]  unlabelled query features
    T  [C, D]  class text prototypes
    S  [M, D]  labelled shot features (M may be 0)
    Ys [M, C]  one-hot shot labels
    s          logit scale (SigLIP's exp(logit_scale), ~117)
Every method returns scores [U, C]; argmax = prediction.

Methods
    zeroshot      cosine to text prototypes                                    (inductive)
    tip_adapter   Zhang et al., ECCV 2022 - training-free cache model          (inductive, k>=1)
    lp_plus_plus  LP++-style linear probe, weights = learned W + alpha_c * t_c (inductive, k>=1)
                  (Huang et al., CVPR 2024; re-implemented with Lipschitz step sizes)
    label_prop    ZLaP-style label propagation on a text+image kNN graph       (transductive)
                  (Stojnic et al., CVPR 2024; simplified re-implementation)
    transclip     TransCLIP-style GMM + Laplacian + KL-to-text objective       (transductive)
                  (Zanella et al., NeurIPS 2024; own re-implementation from the
                  paper - the official code is AGPL-3.0 and is NOT copied here)
"""

import torch


def zeroshot(X, T, s):
    return s * X @ T.T


def tip_adapter(X, T, S, Ys, s, alpha=1.0, beta=5.5):
    out = zeroshot(X, T, s)
    if S.shape[0] == 0:
        return out
    aff = torch.exp(-beta * (1.0 - X @ S.T))
    return out + alpha * aff @ Ys


def lp_plus_plus(X, T, S, Ys, s, steps=300):
    """LP++-style probe (Huang et al., CVPR 2024): class weights W_c + alpha_c * t_c,
    fitted on the shots by full-batch gradient descent with step sizes 1/L from the
    Lipschitz constants of the softmax cross-entropy (as in the paper), starting from
    W = 0, alpha = 1, i.e. exactly at the zero-shot classifier. `steps` (early stopping)
    is the only knob. Replaces an Adam-based version that diverged on some episodes."""
    if S.shape[0] == 0:
        return zeroshot(X, T, s)
    M, C = S.shape[0], T.shape[0]
    S, T, Ys = S.float(), T.float(), Ys.float()           # fp32: identical predictions, ~30x faster on T4
    W = torch.zeros_like(T)
    alpha = torch.ones(C, dtype=S.dtype, device=S.device)
    StT = S @ T.T                                                         # [M, C]
    sig = torch.linalg.matrix_norm(S, ord=2)
    lr_w = M / (s * s * sig ** 2)
    lr_a = M / (s * s * (StT ** 2).sum(0).max().clamp_min(1e-12))
    for _ in range(steps):
        G = (torch.softmax(s * (S @ W.T + StT * alpha), -1) - Ys) * (s / M)
        W = W - lr_w * (G.T @ S)
        alpha = alpha - lr_a * (G * StT).sum(0)
    return s * (X.float() @ W.T + (X.float() @ T.T) * alpha)


def _knn_affinity(G, k, gamma):
    """Symmetric kNN graph from a cosine matrix G [N, N] (self excluded)."""
    N = G.shape[0]
    k = max(1, min(k, N - 1))
    G = G.clone()
    G.fill_diagonal_(-1.0)
    vals, idx = G.topk(k, dim=1)
    W = torch.zeros_like(G)
    W.scatter_(1, idx, vals.clamp_min(0.0) ** gamma)
    return torch.maximum(W, W.T)


def label_prop(X, T, S, Ys, s, k_img=10, k_txt=3, gamma=3.0, lam=0.5, alpha=0.8):
    """Propagate text-node and shot labels over a bi-modal graph
    nodes = [text (C) | shots (M) | queries (U)]. Image-image edges: kNN cosine^gamma.
    Image-text edges: lam * zero-shot probability for each image's top-k_txt classes
    (a per-modality neighbour search, so the small text-image cosines are not
    swamped by image-image similarities). Closed form Z = (I - alpha S)^-1 Y."""
    C, M, U = T.shape[0], S.shape[0], X.shape[0]
    I_feats = torch.cat([S, X], 0)
    Nimg = M + U
    W_ii = _knn_affinity(I_feats @ I_feats.T, k_img, gamma)
    P = torch.softmax(s * I_feats @ T.T, dim=-1)                          # [Nimg, C]
    kt = min(k_txt, C)
    top = P.topk(kt, dim=1)
    W_it = torch.zeros_like(P).scatter_(1, top.indices, lam * top.values)
    N = C + Nimg
    W = torch.zeros(N, N, device=X.device, dtype=torch.float64)
    W[C:, C:] = W_ii.double()
    W[C:, :C] = W_it.double()
    W[:C, C:] = W_it.T.double()
    dinv = W.sum(1).clamp_min(1e-12).rsqrt()
    Sn = dinv[:, None] * W * dinv[None, :]
    Y = torch.zeros(N, C, device=X.device, dtype=torch.float64)
    Y[:C] = torch.eye(C, device=X.device, dtype=torch.float64)
    if M:
        Y[C:C + M] = Ys.double()
    A = torch.eye(N, device=X.device, dtype=torch.float64) - alpha * Sn
    Z = torch.linalg.solve(A, Y)
    return Z[C + M:].float()


def transclip(X, T, S, Ys, s, k_nn=3, tau=0.1, lam_kl=1.0, n_outer=10, n_inner=5, eps=1e-6):
    """TransCLIP-style transductive inference.
    Maximises  sum_i z_i . (tau * log N(x_i | mu, diag(var)))       GMM term
             + sum_ij w_ij z_i . z_j                                  Laplacian term
             - lam_kl * sum_i KL(z_i || yhat_i)                       text (zero-shot) prior
    with block updates of z (softmax), mu and var. Shots keep their one-hot labels and
    contribute to the class statistics. `tau` tempers the 768-d log-likelihood, which
    otherwise dominates the text prior (tuned on validation classes)."""
    M = S.shape[0]
    logy = torch.log_softmax(s * X @ T.T, dim=-1)                         # [U, C]
    z = logy.exp()
    W = _knn_affinity(X @ X.T, k_nn, 1.0)
    allX = torch.cat([S, X], 0) if M else X

    def stats(z):
        zall = torch.cat([Ys, z], 0) if M else z                          # [M+U, C]
        mass = zall.sum(0).clamp_min(eps)                                 # [C]
        mu = (zall.T @ allX) / mass[:, None]                              # [C, D]
        # shared diagonal variance: mass-weighted mean of per-class E[x^2] - mu^2
        diff2 = (zall.T @ (allX ** 2)) / mass[:, None] - mu ** 2          # [C, D]
        var = ((diff2 * mass[:, None]).sum(0) / mass.sum()).clamp_min(eps)
        return mu, var

    mu, var = stats(z)
    for _ in range(n_outer):
        inv = 1.0 / var
        # log N up to a constant: -0.5 * sum_d (x_d - mu_cd)^2 / var_d
        ll = -0.5 * ((X ** 2) @ inv[:, None] - 2 * X @ (mu * inv).T
                     + ((mu ** 2) * inv).sum(1)[None, :])                 # [U, C]
        for _ in range(n_inner):
            z = torch.softmax(tau * ll + lam_kl * logy + W @ z, dim=-1)
        mu, var = stats(z)
    return z


METHODS = {
    "Zero-Shot SigLIP": lambda ep, s, hp: zeroshot(ep.queries, ep.text, s),
    "Tip-Adapter": lambda ep, s, hp: tip_adapter(ep.queries, ep.text, ep.shots, ep.y_shots, s,
                                                 **hp.get("Tip-Adapter", {})),
    "LP++ (re-impl.)": lambda ep, s, hp: lp_plus_plus(ep.queries, ep.text, ep.shots, ep.y_shots, s,
                                                     **hp.get("LP++ (re-impl.)", {})),
    "Label Propagation (ZLaP-style)": lambda ep, s, hp: label_prop(
        ep.queries, ep.text, ep.shots, ep.y_shots, s, **hp.get("Label Propagation (ZLaP-style)", {})),
    "TransCLIP (re-impl.)": lambda ep, s, hp: transclip(
        ep.queries, ep.text, ep.shots, ep.y_shots, s, **hp.get("TransCLIP (re-impl.)", {})),
}
INDUCTIVE_FEWSHOT = {"Tip-Adapter", "LP++ (re-impl.)"}     # identical to zero-shot at k=0
TRANSDUCTIVE = {"Label Propagation (ZLaP-style)", "TransCLIP (re-impl.)"}

GRIDS = {
    "LP++ (re-impl.)": [dict(steps=n) for n in (50, 300, 1000)],
    "Tip-Adapter": [dict(alpha=a, beta=b) for a in (1.0, 2.0, 5.0, 10.0) for b in (1.0, 3.0, 5.5)],
    "Label Propagation (ZLaP-style)": [dict(k_img=k, lam=l, alpha=a)
                                       for k in (5, 10) for l in (0.1, 0.5, 1.0) for a in (0.5, 0.8, 0.95)],
    "TransCLIP (re-impl.)": [dict(tau=t, lam_kl=l) for t in (0.01, 0.1, 0.3, 1.0, 3.0) for l in (0.5, 1.0)],
}
