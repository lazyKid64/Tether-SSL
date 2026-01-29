"""
product_manifold.py

Re-implementation with three key improvements over the baseline:

1. Random permutation of component order – Every batch shuffles the supplied
   `manifold_list` so that all `K!` permutations appear with equal probability.
2. Per-K quadratic threshold model – We now pre-compute an empirical mapping

       threshold = a_K * p² + b_K * p + c_K

   for each `K∈{1,2,3,4}` (where *p* is the desired positive-class fraction).
   This nonlinear form captures the mild curvature observed in the empirical
   relationship while remaining analytically simple. The three coefficients are
   cached the first time any `estimate_threshold(K,…)` call is made.

All public signatures and return values are unchanged.
"""

from __future__ import annotations
import os
import random
import itertools
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
try:
    from cone import get_or_generate_data_cone  # noqa: F401 – keep import side-effects
    from cylinder import get_or_generate_data_cylinder
    from FlatTorus import get_or_generate_data_torus
    from Sphere import get_or_generate_data_sphere
    from swiss_roll import get_or_generate_data as get_or_generate_data_swissroll
except ImportError:
    from .cone import get_or_generate_data_cone  # noqa: F401 – keep import side-effects
    from .cylinder import get_or_generate_data_cylinder
    from .FlatTorus import get_or_generate_data_torus
    from .Sphere import get_or_generate_data_sphere
    from .swiss_roll import get_or_generate_data as get_or_generate_data_swissroll

# ----------------------------------------------------------------------------- 
# 1. Intrinsic distance helpers (unchanged)
# ----------------------------------------------------------------------------- 

def sphere_distance(p, q):
    dot = torch.sum(p * q, dim=-1).clamp(-1.0, 1.0)
    return torch.acos(dot)

def cylinder_distance(p, q):
    theta_p, theta_q = torch.atan2(p[..., 1], p[..., 0]), torch.atan2(q[..., 1], q[..., 0])
    dtheta = torch.abs(theta_p - theta_q)
    dtheta = torch.minimum(dtheta, 2 * torch.pi - dtheta)
    dz = torch.abs(p[..., 2] - q[..., 2])
    return torch.sqrt(dtheta ** 2 + dz ** 2)

def torus_distance(p, q):
    theta_p, phi_p = p[..., 0], p[..., 1]
    theta_q, phi_q = q[..., 0], q[..., 1]
    dtheta = torch.abs(theta_p - theta_q)
    dtheta = torch.minimum(dtheta, 2 * torch.pi - dtheta)
    dphi = torch.abs(phi_p - phi_q)
    dphi = torch.minimum(dphi, 2 * torch.pi - dphi)
    return torch.sqrt(dtheta ** 2 + dphi ** 2)

def cone_distance(p, q):
    s_p = torch.norm(p[..., :2], dim=-1) / torch.sin(p[..., 3])
    s_q = torch.norm(q[..., :2], dim=-1) / torch.sin(q[..., 3])
    theta_p, theta_q = torch.atan2(p[..., 1], p[..., 0]), torch.atan2(q[..., 1], q[..., 0])
    dtheta = torch.abs(theta_p - theta_q)
    dtheta = torch.minimum(dtheta, 2 * torch.pi - dtheta)
    alpha_avg = 0.5 * (p[..., 3] + q[..., 3])
    return torch.sqrt(s_p ** 2 + s_q ** 2 - 2 * s_p * s_q * torch.cos(torch.sin(alpha_avg) * dtheta))

def swissroll_distance(p, q):
    t_p = (p[..., 0] ** 2 + p[..., 1] ** 2) ** 0.25
    t_q = (q[..., 0] ** 2 + q[..., 1] ** 2) ** 0.25
    return torch.abs(t_p - t_q)

# ----------------------------------------------------------------------------- 
# 2. K-NN helper (unchanged)
# ----------------------------------------------------------------------------- 

def smallest_k_indices(inv_distance_matrix: torch.Tensor, k: int) -> torch.Tensor:
    mat = inv_distance_matrix.clone()
    mat.fill_diagonal_(float(-1))
    return torch.topk(mat, k, dim=-1).indices

# ----------------------------------------------------------------------------- 
# 3. Product geodesic matrix (accepts both "swissroll" and "swiss_roll")
# ----------------------------------------------------------------------------- 

def _canon(typ: str) -> str:
    """Canonicalize manifold type string."""
    return "swissroll" if typ in {"swissroll", "swiss_roll"} else typ

def compute_product_geodesic_distance(raw: torch.Tensor, dims: List[int], types: List[str]) -> torch.Tensor:
    """
    Compute the pairwise product geodesic distance matrix for points on a product manifold.
    
    Args:
        raw (torch.Tensor): Tensor of shape [n_samples, D_total] containing product data
        dims (List[int]): List of dimensions for each component manifold
        types (List[str]): List of manifold types corresponding to each component
        
    Returns:
        torch.Tensor: Distance matrix of shape [n_samples, n_samples]
    """
    n = raw.size(0)
    D2 = torch.zeros(n, n, device=raw.device)
    start = 0
    for d, t in zip(dims, types):
        comp = raw[:, start:start + d]
        dist = torch.zeros_like(D2)
        for i in range(n):
            for j in range(n):
                typ = _canon(t)
                if typ == "sphere":
                    dist[i, j] = sphere_distance(comp[i], comp[j])
                elif typ == "cylinder":
                    dist[i, j] = cylinder_distance(comp[i], comp[j])
                elif typ == "torus":
                    dist[i, j] = torus_distance(comp[i], comp[j])
                elif typ == "cone":
                    dist[i, j] = cone_distance(comp[i], comp[j])
                elif typ == "swissroll":
                    dist[i, j] = swissroll_distance(comp[i], comp[j])
                else:
                    raise ValueError(f"Unsupported manifold: {typ}")
        D2 += dist ** 2
        start += d
    return torch.sqrt(D2)

# ----------------------------------------------------------------------------- 
# 4. Empirical per-K quadratic threshold model
# ----------------------------------------------------------------------------- 
_MAX_K = 4
_MODEL_COEFFS: dict[int, Tuple[float, float, float]] = {}  # a,b,c per K


def _build_dataset(K: int, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a dataset of threshold vs. positive class ratio for given K.
    
    Args:
        K (int): Number of component manifolds
        device (torch.device): Computation device
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: Arrays of ratios and thresholds
    """
    rng = np.random.default_rng(0)
    thrs = np.linspace(1.0, 6.0, 17)
    ratios_collected, thr_collected = [], []
    base = ["sphere", "cylinder", "torus", "swissroll"][:K]
    for thr in thrs:
        reps = []
        for _ in range(3):
            perm = rng.permutation(base).tolist()
            out = get_or_generate_data_product(
                manifold_list=perm,
                epoch=0,
                batch_size=200,
                n_samples=100,
                scale_rbf=10.0,
                k_nn=6,
                device=device,
                label_percent=100,
                context_size=40,
                k_feat=4,
                prod_threshold=thr,
                random_permute=False,
                force=True,
            )
            reps.append(out[2][0].float().mean().item())
        ratios_collected.append(np.mean(reps))
        thr_collected.append(thr)
    return np.array(ratios_collected), np.array(thr_collected)


def _fit_if_needed(device: torch.device = torch.device("cpu")) -> None:
    """Fit the threshold estimation model for all K if not already done."""
    if len(_MODEL_COEFFS) == _MAX_K:
        return
    for K in range(1, _MAX_K + 1):
        ratios, thrs = _build_dataset(K, device)
        coeffs = np.polyfit(ratios, thrs, deg=2)  # returns [a, b, c]
        _MODEL_COEFFS[K] = tuple(float(c) for c in coeffs)


def estimate_threshold(K: int, target_ratio: float, device: torch.device = torch.device("cpu")) -> float:
    """
    Estimate threshold value to achieve target positive class ratio for K manifolds.
    
    Args:
        K (int): Number of component manifolds
        target_ratio (float): Desired positive class ratio (0-1)
        device (torch.device): Computation device
        
    Returns:
        float: Estimated threshold value
    """
    if K not in {1, 2, 3, 4}:
        raise ValueError("K must be 1,2,3,4 – got %d" % K)
    if not (0 < target_ratio < 1):
        raise ValueError("target_ratio must be in (0,1)")
    _fit_if_needed(device)
    a, b, c = _MODEL_COEFFS[K]
    thr = a * target_ratio ** 2 + b * target_ratio + c
    # clamp to empirical min/max to prevent extreme extrapolation
    thr = float(np.clip(thr, 0.5, 8.0))
    return thr

# ----------------------------------------------------------------------------- 
# 5. Main function
# ----------------------------------------------------------------------------- 

def get_or_generate_data_product(
    manifold_list: List[str],
    epoch: int,
    batch_size: int,
    n_samples: int,
    scale_rbf: float,
    k_nn: int,
    device: torch.device,
    label_percent: float,
    context_size: int,
    k_feat: int,
    data_dir: str = "./cached_data",
    force: bool = False,
    prod_threshold: Optional[float] = None,
    target_ratio: Optional[float] = None,
    random_permute: bool = True,
    args=None,
):
    """
    Generate (or load cached) data for a product manifold with optimized performance.
    
    Returns:
        Tuple containing product manifold data and related tensors
    """
    # default prod_threshold kept if caller overwrites later
    # if prod_threshold is None and target_ratio is None:
    #     prod_threshold = 2.9
    # prod_threshold = 3.5
    # print(prod_threshold)
    os.makedirs(data_dir, exist_ok=True)

    manifold_str = '_'.join(sorted(manifold_list))
    param_suffix = ""
    if args is not None:
        if (hasattr(args, 'min_cylinder_radius') and args.min_cylinder_radius is not None and 
            hasattr(args, 'max_cylinder_radius') and args.max_cylinder_radius is not None):
            param_suffix += f"_cylRadius_{args.min_cylinder_radius:.4f}_{args.max_cylinder_radius:.4f}"
        if (hasattr(args, 'min_cylinder_height') and args.min_cylinder_height is not None and 
            hasattr(args, 'max_cylinder_height') and args.max_cylinder_height is not None):
            param_suffix += f"_cylHeight_{args.min_cylinder_height:.4f}_{args.max_cylinder_height:.4f}"
        if hasattr(args, 'fixed_cone_angle') and args.fixed_cone_angle is not None:
            param_suffix += f"_coneAngle_{args.fixed_cone_angle:.4f}"
        elif (hasattr(args, 'min_cone_angle') and args.min_cone_angle is not None and 
              hasattr(args, 'max_cone_angle') and args.max_cone_angle is not None):
            param_suffix += f"_coneAngleRange_{args.min_cone_angle:.4f}_{args.max_cone_angle:.4f}"
        if hasattr(args, 'target_ratio') and args.target_ratio is not None:
            target_ratio = args.target_ratio
        if hasattr(args, 'correct_adj') and args.correct_adj is not None:
            param_suffix += f"_correct_adj_{args.correct_adj}"

    if target_ratio is not None and prod_threshold is None:
        prod_threshold = estimate_threshold(len(manifold_list), target_ratio, device=device)
    if prod_threshold is None:
        prod_threshold = 0.5

    if target_ratio is not None:
        cache_file = os.path.join(data_dir, f"product_manifold_{manifold_str}_epoch_{epoch}_ratio_{target_ratio:.2f}{param_suffix}.pt")
    else:
        cache_file = os.path.join(data_dir, f"product_manifold_{manifold_str}_epoch_{epoch}_threshold_{float(prod_threshold):.2f}{param_suffix}.pt")

    try:
        if (not force) and os.path.exists(cache_file):
            cached_data = torch.load(cache_file)
            return (
                cached_data['prod_raw_data'],
                cached_data['prod_lap'],
                cached_data['prod_labels'],
                cached_data['prod_adj'],
                cached_data['labeled_indices'],
                cached_data['context_indices'],
                cached_data['query_indices'],
                cached_data['prod_ev']
            )
    except Exception:
        # fall through to generation
        pass

    # Setup CUDA streams if available (kept but used conservatively)
    streams = []
    if torch.cuda.is_available() and device.type == 'cuda':
        for _ in range(min(4, max(1, batch_size))):
            streams.append(torch.cuda.Stream(device))

    # fetch/generate components (no permutation yet)
    comp_outs = []
    comp_batch_sizes = []
    for m in manifold_list:
        if m == "cone":
            if args is not None:
                args.cone_return_all = True
            o = get_or_generate_data_cone(epoch, batch_size, n_samples, scale_rbf, k_nn, device,
                                         label_percent, context_size, k_feat, data_dir, force, args=args)
        elif m == "cylinder":
            o = get_or_generate_data_cylinder(epoch, batch_size, n_samples, scale_rbf, k_nn, device,
                                             label_percent, context_size, k_feat, data_dir, force, args=args)
        elif m == "torus":
            o = get_or_generate_data_torus(epoch, batch_size, n_samples, scale_rbf, k_nn, device,
                                          label_percent, context_size, k_feat, data_dir, force)
        elif m == "sphere":
            o = get_or_generate_data_sphere(epoch, batch_size, n_samples, scale_rbf, k_nn, device,
                                           label_percent, context_size, k_feat, data_dir, force)
        elif m in {"swissroll", "swiss_roll"}:
            o = get_or_generate_data_swissroll(epoch, batch_size, n_samples, scale_rbf, k_nn, device,
                                              label_percent, context_size, k_feat, data_dir, force)
        else:
            raise ValueError(f"Unsupported manifold {m}")
        comp_outs.append(o)
        try:
            comp_batch_sizes.append(o[0].shape[0])
        except Exception:
            comp_batch_sizes.append(1)
        # print(batch_size)
        # print(o[0].shape)
    import pdb
    # pdb.set_trace()
    # Normalize component outputs to requested batch_size by repeating smaller batches.
    normalized_comp_outs = []
    for o, B_comp in zip(comp_outs, comp_batch_sizes):
        raw = o[0]
        if raw.shape[0] == batch_size:
            normalized_comp_outs.append(o)
            continue
        # repeat along batch dimension
        reps = int((batch_size + B_comp - 1) // B_comp)
        raw_rep = raw.repeat(reps, 1, 1)[:batch_size]
        new_o = list(o)
        new_o[0] = raw_rep
        # best-effort replicate other batched tensors in returned tuple
        for idx in range(1, len(new_o)):
            try:
                field = new_o[idx]
                if isinstance(field, torch.Tensor) and field.shape[0] == B_comp:
                    new_o[idx] = field.repeat(reps, *([1] * (field.dim() - 1)))[:batch_size]
            except Exception:
                pass
        normalized_comp_outs.append(tuple(new_o))
    comp_outs = normalized_comp_outs

    # Create data structures to hold results (prod_raw_data lazy init)
    prod_raw_data = None
    prod_lap = torch.zeros((batch_size, n_samples, n_samples), device=device)
    prod_adj = torch.zeros((batch_size, n_samples, n_samples), device=device)
    prod_ev = torch.zeros((batch_size, n_samples, k_feat), device=device)
    prod_labels = torch.zeros((batch_size, n_samples), dtype=torch.long, device=device)

    # Pre-compute permutations if using random permutation
    if random_permute and len(manifold_list) > 1:
        permutations = [torch.randperm(len(manifold_list)).tolist() for _ in range(batch_size)]
    else:
        permutations = [list(range(len(manifold_list)))] * batch_size

    is_cone = {i: _canon(manifold_list[i]) == "cone" for i in range(len(manifold_list))}
    full_dims_by_batch = {}
    reduced_dims_by_batch = {}

    max_concurrent = 1
    for b_start in tqdm(range(0, batch_size, max_concurrent), desc="product-batches"):
        b_end = min(b_start + max_concurrent, batch_size)
        current_range = range(b_start, b_end)

        for b_idx, b in enumerate(current_range):
            stream = streams[b_idx % len(streams)] if streams else None
            with torch.cuda.stream(stream) if stream else nullcontext():
                perm = permutations[b]

                # Calculate full and reduced dimensions using perm values
                full_dims = [comp_outs[p][0].shape[2] for p in perm]
                reduced_dims = [3 if is_cone[p] else comp_outs[p][0].shape[2] for p in perm]
                full_dims_by_batch[b] = full_dims
                reduced_dims_by_batch[b] = reduced_dims

                types = [manifold_list[p] for p in perm]

                # Build X_full and X_reduced parts
                X_parts_full = []
                X_parts_reduced = []
                # import pdb
                # pdb.set_trace()
                for p in perm:
                    comp_raw = comp_outs[p][0][b]  # safe because we normalized component batches
                    comp_raw = comp_raw.to(device)

                    if is_cone[p]:
                        X_parts_full.append(comp_raw)
                        X_parts_reduced.append(comp_raw[:, :3])
                    else:
                        X_parts_full.append(comp_raw)
                        X_parts_reduced.append(comp_raw)
                # import pdb
                # pdb.set_trace()
                X_full = torch.cat(X_parts_full, dim=1).to(device)
                X_reduced = torch.cat(X_parts_reduced, dim=1).to(device)

                if prod_raw_data is None:
                    prod_raw_data = torch.zeros((batch_size, n_samples, X_reduced.shape[1]), device=device)

                prod_raw_data[b] = X_reduced

                # Compute distances, adjacency and laplacian
                D = compute_product_geodesic_distance_optimized(X_full, full_dims, types, device)
                A = torch.exp(-scale_rbf * D ** 2)
                A_copy = A.clone()
                A_copy.fill_diagonal_(-1)
                _, idx = torch.topk(A_copy, k_nn, dim=1)

                adj = torch.zeros_like(A)
                adj = adj + torch.eye(n_samples, device=device) * 1e-6

                if hasattr(args, 'correct_adj') and args.correct_adj is not None:
                    idx_k = smallest_k_indices(A, k_nn)
                    for i in range(n_samples):
                        for j in idx_k[i]:
                            adj[i, j] = A[i, j]
                            adj[j, i] = A[j, i]
                else:
                    row_indices = torch.arange(n_samples, device=device).unsqueeze(1).expand(-1, k_nn)
                    adj[row_indices, idx] = A[row_indices, idx]
                    adj = adj + adj.t() - adj * adj.t()

                deg = adj.sum(dim=1).clamp(min=1e-6)
                D_inv_sqrt = torch.diag(deg.pow(-0.5))
                try:
                    L = torch.eye(n_samples, device=device) - D_inv_sqrt @ adj @ D_inv_sqrt
                    vals, vecs = torch.linalg.eigh(L)
                except Exception:
                    adj = adj + torch.eye(n_samples, device=device) * 1e-4
                    deg = adj.sum(dim=1).clamp(min=1e-4)
                    D_inv_sqrt_values = deg.pow(-0.5)
                    D_inv_sqrt_values = torch.where(
                        torch.isnan(D_inv_sqrt_values) | torch.isinf(D_inv_sqrt_values),
                        torch.ones_like(D_inv_sqrt_values) * 1e-4,
                        D_inv_sqrt_values
                    )
                    D_inv_sqrt_outer = torch.outer(D_inv_sqrt_values, D_inv_sqrt_values)
                    L = torch.eye(n_samples, device=device) - D_inv_sqrt_outer * adj
                    if torch.isnan(L).any() or torch.isinf(L).any():
                        L = torch.where(torch.isnan(L) | torch.isinf(L), torch.zeros_like(L), L)
                        L = 0.5 * (L + L.t())
                        L = L + torch.eye(n_samples, device=device) * 1e-4
                    try:
                        vals, vecs = torch.linalg.eigh(L)
                    except Exception:
                        vecs = torch.eye(n_samples, device=device)[:, :k_feat]
                        vals = torch.ones(k_feat, device=device)

                prod_lap[b] = L
                prod_adj[b] = adj
                prod_ev[b] = vecs[:, :k_feat]

                # Label assignment
                c_idx = torch.randint(0, n_samples, (1,)).item()
                center = X_full[c_idx]
                d_prod = compute_product_point_distances(X_full, center, full_dims, types, device)
                prod_labels[b] = (d_prod < prod_threshold).long()

    if device.type == 'cuda':
        torch.cuda.synchronize()

    # Generate indices for in-context learning
    n_labeled = int(n_samples * label_percent / 100)
    labeled_indices = torch.stack([torch.randperm(n_samples, device=device)[:n_labeled] 
                                  for _ in range(batch_size)])
    context_indices = torch.stack([torch.randperm(n_labeled, device=device)[:context_size] 
                                  for _ in range(batch_size)])
    all_idx = torch.arange(n_labeled, device=device).expand(batch_size, n_labeled)
    mask = torch.zeros_like(all_idx, dtype=torch.bool)
    if context_size > 0:
        batch_indices = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, context_size)
        mask[batch_indices, context_indices] = True
    query_indices = all_idx[~mask].view(batch_size, n_labeled - min(context_size, n_labeled))

    cached_data = {
        'prod_raw_data': prod_raw_data,
        'prod_lap': prod_lap,
        'prod_labels': prod_labels,
        'prod_adj': prod_adj,
        'labeled_indices': labeled_indices,
        'context_indices': context_indices,
        'query_indices': query_indices,
        'prod_ev': prod_ev,
        'reduced_dims': reduced_dims_by_batch,
        'full_dims': full_dims_by_batch,
        'types': manifold_list
    }

    try:
        torch.save(cached_data, cache_file)
    except Exception:
        pass

    return (prod_raw_data, prod_lap, prod_labels, prod_adj,
            labeled_indices, context_indices, query_indices, prod_ev)

# Helper function for optimized distance calculations
def compute_product_geodesic_distance_optimized(X, dims, types, device):
    """
    Optimized function to compute pairwise product geodesic distances.
    """
    n = X.shape[0]
    D_squared = torch.zeros(n, n, device=device)

    start = 0
    for d, t in zip(dims, types):
        comp = X[:, start:start+d]
        typ = _canon(t)
        if typ == "sphere":
            dots = torch.mm(comp, comp.t())
            dots = dots.clamp(-1.0, 1.0)
            dist_sq = torch.acos(dots) ** 2
        elif typ == "cylinder":
            xy = comp[:, :2]
            z = comp[:, 2]
            theta = torch.atan2(xy[:, 1], xy[:, 0])
            theta_diff = theta.unsqueeze(0) - theta.unsqueeze(1)
            theta_diff = torch.abs(theta_diff)
            theta_diff = torch.minimum(theta_diff, 2 * torch.pi - theta_diff)
            z_diff = z.unsqueeze(0) - z.unsqueeze(1)
            z_diff = torch.abs(z_diff)
            dist_sq = theta_diff ** 2 + z_diff ** 2
        elif typ == "torus":
            theta = comp[:, 0]
            phi = comp[:, 1]
            theta_diff = theta.unsqueeze(0) - theta.unsqueeze(1)
            theta_diff = torch.abs(theta_diff)
            theta_diff = torch.minimum(theta_diff, 2 * torch.pi - theta_diff)
            phi_diff = phi.unsqueeze(0) - phi.unsqueeze(1)
            phi_diff = torch.abs(phi_diff)
            phi_diff = torch.minimum(phi_diff, 2 * torch.pi - phi_diff)
            dist_sq = theta_diff ** 2 + phi_diff ** 2
        elif typ == "cone":
            s = torch.norm(comp[:, :2], dim=1) / torch.sin(comp[:, 3])
            theta = torch.atan2(comp[:, 1], comp[:, 0])
            s_outer = s.unsqueeze(0) * s.unsqueeze(1)
            theta_diff = theta.unsqueeze(0) - theta.unsqueeze(1)
            theta_diff = torch.abs(theta_diff)
            theta_diff = torch.minimum(theta_diff, 2 * torch.pi - theta_diff)
            alpha_avg = 0.5 * (comp[:, 3].unsqueeze(0) + comp[:, 3].unsqueeze(1))
            cos_term = torch.cos(torch.sin(alpha_avg) * theta_diff)
            s_squared_sum = s.pow(2).unsqueeze(0) + s.pow(2).unsqueeze(1)
            dist_sq = s_squared_sum - 2 * s_outer * cos_term
        elif typ == "swissroll":
            t = (comp[:, 0] ** 2 + comp[:, 1] ** 2) ** 0.25
            t_diff = t.unsqueeze(0) - t.unsqueeze(1)
            dist_sq = torch.abs(t_diff) ** 2
        else:
            raise ValueError(f"Unsupported manifold: {typ}")
        D_squared += dist_sq
        start += d

    return torch.sqrt(D_squared)

# Helper function for point-to-all distances
def compute_product_point_distances(X, center, dims, types, device):
    """
    Compute distances from a center point to all points efficiently.
    """
    n = X.shape[0]
    dist_sq = torch.zeros(n, device=device)
    start = 0
    for d, t in zip(dims, types):
        comp = X[:, start:start+d]
        center_comp = center[start:start+d]
        typ = _canon(t)
        if typ == "sphere":
            dots = torch.matmul(comp, center_comp)
            dots = dots.clamp(-1.0, 1.0)
            d_comp_sq = torch.acos(dots) ** 2
        elif typ == "cylinder":
            xy = comp[:, :2]
            z = comp[:, 2]
            center_xy = center_comp[:2]
            center_z = center_comp[2]
            theta = torch.atan2(xy[:, 1], xy[:, 0])
            center_theta = torch.atan2(center_xy[1], center_xy[0])
            theta_diff = torch.abs(theta - center_theta)
            theta_diff = torch.minimum(theta_diff, 2 * torch.pi - theta_diff)
            z_diff = torch.abs(z - center_z)
            d_comp_sq = theta_diff ** 2 + z_diff ** 2
        elif typ == "torus":
            theta = comp[:, 0]
            phi = comp[:, 1]
            center_theta = center_comp[0]
            center_phi = center_comp[1]
            theta_diff = torch.abs(theta - center_theta)
            theta_diff = torch.minimum(theta_diff, 2 * torch.pi - theta_diff)
            phi_diff = torch.abs(phi - center_phi)
            phi_diff = torch.minimum(phi_diff, 2 * torch.pi - phi_diff)
            d_comp_sq = theta_diff ** 2 + phi_diff ** 2
        elif typ == "cone":
            s = torch.norm(comp[:, :2], dim=1) / torch.sin(comp[:, 3])
            center_s = torch.norm(center_comp[:2]) / torch.sin(center_comp[3])
            theta = torch.atan2(comp[:, 1], comp[:, 0])
            center_theta = torch.atan2(center_comp[1], center_comp[0])
            theta_diff = torch.abs(theta - center_theta)
            theta_diff = torch.minimum(theta_diff, 2 * torch.pi - theta_diff)
            alpha_avg = 0.5 * (comp[:, 3] + center_comp[3])
            d_comp_sq = s ** 2 + center_s ** 2 - 2 * s * center_s * torch.cos(torch.sin(alpha_avg) * theta_diff)
        elif typ == "swissroll":
            t = (comp[:, 0] ** 2 + comp[:, 1] ** 2) ** 0.25
            center_t = (center_comp[0] ** 2 + center_comp[1] ** 2) ** 0.25
            d_comp_sq = torch.abs(t - center_t) ** 2
        else:
            raise ValueError(f"Unsupported manifold: {typ}")
        dist_sq += d_comp_sq
        start += d
    return torch.sqrt(dist_sq)

# Context manager for clean code with conditional streams
class nullcontext:
    def __enter__(self):
        return None
    def __exit__(self, *args):
        pass

# ----------------------------------------------------------------------------- 
# 6. Diagnostics (unchanged)
# ----------------------------------------------------------------------------- 

def visualize_adjacency_matrix(adj: torch.Tensor, title: str = "Adjacency"):
    plt.figure(figsize=(8, 6))
    plt.imshow(adj.cpu(), cmap="viridis", interpolation="nearest")
    plt.colorbar(label="weight")
    plt.title(title)
    plt.xlabel("i")
    plt.ylabel("j")
    plt.show()

def visualize_product_points(raw: torch.Tensor, labels=None, title="Product points"):
    pts = raw[:, :3].cpu().numpy()
    plt.figure(figsize=(8, 6))
    if labels is not None:
        plt.scatter(pts[:, 0], pts[:, 1], c=labels.cpu().numpy(), cmap="bwr", s=40, alpha=0.8)
    else:
        plt.scatter(pts[:, 0], pts[:, 1], s=40, alpha=0.8)
    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.show()
