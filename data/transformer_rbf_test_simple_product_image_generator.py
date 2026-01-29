#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
arch_runner_image_arch6_only.py

保留仅包含 arch6 (Lap + PE + ICL) 的训练/测试实现，支持 Image 数据 (ImageNet/CIFAR) 的集成。
优先使用 product_manifold / image_data 生成器，缺少时回退到 swiss-roll 生成。
支持 Slurm 切分参数：--slurm_all, --slurm_id
"""

import argparse
import os
import json
import random
import traceback
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# ----------------- Import Dynamic Modules -----------------
# 1. Base Model (image-modified transformer)
try:
    from joint_model_image_modified import EndToEndLapPEICLTransformer  # type: ignore
    REAL_BASE_AVAILABLE = True
except Exception:
    EndToEndLapPEICLTransformer = None
    REAL_BASE_AVAILABLE = False

# 2. Product Manifold Generator
try:
    from product_manifold import get_or_generate_data_product
    PRODUCT_MANIFOLD_AVAILABLE = True
except Exception:
    get_or_generate_data_product = None
    PRODUCT_MANIFOLD_AVAILABLE = False

# 3. Image Data Generator (optional)
try:
    from image_data_scale import get_or_generate_data_image
    IMAGE_DATA_AVAILABLE = True
except Exception as e:
    # keep silent but mark unavailable
    get_or_generate_data_image = None
    IMAGE_DATA_AVAILABLE = False

# ---------------- Dummy base model fallback ----------------
class DummyICL:
    def __init__(self, device):
        self.device = device
    def train_step(self, pe_features, labels, labeled_indices, context_indices, query_indices):
        loss = torch.tensor(0.1, device=self.device)
        context_loss = torch.tensor(0.05, device=self.device)
        query_loss = torch.tensor(0.05, device=self.device)
        acc = torch.tensor(float(random.random()), device=self.device)
        B = labels.size(0)
        Nq = query_indices.size(1)
        pred = torch.randint(0, 2, (B, Nq), device=self.device)
        return loss, context_loss, query_loss, acc, pred

class DummyLapModel(nn.Module):
    def __init__(self, raw_dim, k_feat):
        super().__init__()
        self.raw_dim = raw_dim
        self.k_feat = k_feat
    def forward(self, x):
        B, N, D = x.shape
        return torch.randn(B, N, self.k_feat + 2, device=x.device)

class DummyPEModel(nn.Module):
    def __init__(self, raw_dim, k_feat):
        super().__init__()
        self.k_feat = k_feat
    def forward(self, x):
        B, N, D = x.shape
        return torch.randn(B, N, self.k_feat + 1, device=x.device)

class DummyBaseModel(nn.Module):
    def __init__(self, device, raw_dim, k_feat):
        super().__init__()
        self.device = device
        self.raw_dim = raw_dim
        self.k_feat = k_feat
        self.lap_model = DummyLapModel(raw_dim, k_feat)
        self.pe_model = DummyPEModel(raw_dim, k_feat)
        self.icl_tf = DummyICL(device)
    def forward(self, raw):
        Z_lap_out = self.lap_model(raw)
        Z_pe_out = self.pe_model(raw)
        return Z_lap_out, Z_pe_out

# ---------------- Swiss-roll fallback utilities ----------------
import numpy as _np

def gen_random_data(n_batch, n_samples, type='swissroll'):
    if type == 'swissroll':
        n0 = int(n_samples)
        t0 = torch.rand(size=(n_batch, n0))
        t0, _ = torch.sort(t0, dim=1)
        x0 = (t0 ** 2) * torch.cos(t0 * 4 * torch.pi)
        y0 = (t0 ** 2) * torch.sin(t0 * 4 * torch.pi)
        data = torch.cat((x0[:, :, None], y0[:, :, None]), dim=2)
        return t0, data
    else:
        raise ValueError("Only swissroll supported here")

def generate_small_swiss_roll_in_3d(n_samples=100, scale_rbf=10, k_nn=6, seed=0, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    _np.random.seed(seed)
    n_batch = 1
    t0 = torch.rand(size=(n_batch, n_samples))
    t0, _ = torch.sort(t0, dim=1)
    x0 = (t0 ** 2) * torch.cos(t0 * 4 * torch.pi)
    y0 = (t0 ** 2) * torch.sin(t0 * 4 * torch.pi)
    data2d = torch.cat([x0[:,:,None], y0[:,:,None]], dim=2)
    z_col = torch.ones((1, n_samples, 1), dtype=data2d.dtype)
    data3d = torch.cat([data2d, z_col], dim=2).to(device)
    dist_sq = torch.cdist(data3d[0], data3d[0], p=2)**2
    A_rbf = torch.exp(-scale_rbf*dist_sq).to(device)
    # Simple kNN connectivity (symmetric)
    n = n_samples
    adjacency = torch.zeros((n, n), device=device)
    k_nn = min(k_nn, n-1)
    vals, idx = torch.topk(A_rbf, k=k_nn+1, dim=1)
    for i in range(n):
        for j in idx[i]:
            if j != i and j < n:
                adjacency[i, j] = A_rbf[i, j]
                adjacency[j, i] = A_rbf[j, i]
    deg = adjacency.sum(dim=1)
    deg[deg < 1e-10] = 1e-10
    D_inv_sqrt = torch.diag(deg.pow(-0.5))
    L = torch.eye(n, device=device) - D_inv_sqrt @ adjacency @ D_inv_sqrt
    labels = (t0[0] < torch.median(t0[0])).long().cpu().numpy()
    xyz = data3d[0].cpu().numpy()
    return L, xyz, labels, adjacency.cpu().numpy()

def get_or_generate_data_fallback(epoch, batch_size, n_samples, scale_rbf, k_nn, device, label_percent, context_size, k_feat, data_dir="./cached_data", force=False):
    raw_data_batch = []
    real_lap_batch = []
    labels_batch = []
    adjacency_batch = []
    for b in range(batch_size):
        L_true, xyz, labels_np, adjacency = generate_small_swiss_roll_in_3d(
            n_samples=n_samples, scale_rbf=scale_rbf, k_nn=k_nn, seed=epoch*batch_size + b, device=device
        )
        raw_data_batch.append(torch.from_numpy(xyz).float())
        real_lap_batch.append(L_true)
        labels_batch.append(torch.from_numpy(labels_np))
        adjacency_batch.append(torch.from_numpy(adjacency).float())
    raw_data = torch.stack(raw_data_batch, dim=0).to(device)
    real_lap = torch.stack(real_lap_batch, dim=0).to(device)
    labels_tensor = torch.stack(labels_batch, dim=0).to(device)
    real_adj = torch.stack(adjacency_batch, dim=0).to(device)
    n_labeled = int(n_samples * label_percent / 100)
    labeled_indices = torch.stack([torch.randperm(n_samples)[:n_labeled] for _ in range(batch_size)], dim=0).to(device)
    context_positions = torch.stack([torch.randperm(n_labeled)[:min(context_size, max(1, n_labeled-1))] for _ in range(batch_size)], dim=0).to(device)
    all_indices = torch.arange(n_labeled).expand(batch_size, n_labeled).to(device)
    mask = torch.zeros(batch_size, n_labeled, dtype=torch.bool).to(device)
    for i in range(batch_size):
        mask[i].scatter_(0, context_positions[i], True)
    query_positions = all_indices[~mask].view(batch_size, n_labeled - context_positions.size(1)).to(device)
    real_eigs = []
    for b in range(batch_size):
        _, vecs = torch.linalg.eigh(real_lap[b])
        real_eigs.append(vecs[:, :k_feat])
    real_ev = torch.stack(real_eigs, dim=0)
    return raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_positions, query_positions, real_ev

# ---------------- ArchitectureTester (arch6 only) ----------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class ArchitectureTester:
    def __init__(self, args, device=None):
        self.args = args
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.n_samples = args.n_samples
        self.batch_size = args.batch_size
        self.raw_dim = args.raw_dim
        self.k_feat = args.k_feat
        self.scale_rbf = args.scale_rbf
        self.label_percent = args.label_percent
        self.context_size = args.context_size
        self.manifold_list = args.manifold_list.split(',') if args.manifold_list else ['swiss_roll']
        self.is_image_task = 'image_data' in self.manifold_list or args.dataset_type in ['imagenet100', 'imagenet10', 'cifar10', 'cifar100']
        self.base_model = None
        self.trained_states = {}
        print(f"Device: {self.device}; preset training context_size: {self.context_size}")
        if self.is_image_task:
            print("Detected Image Task Configuration.")

    def build_base_model(self):
        a = self.args
        current_raw_dim = self.raw_dim
        if REAL_BASE_AVAILABLE and EndToEndLapPEICLTransformer is not None:
            m = EndToEndLapPEICLTransformer(
                n_samples=self.n_samples,
                raw_dim=current_raw_dim,
                lap_n_layer=4, lap_n_head=2, lap_var=0.1,
                pe_n_layer=6, pe_n_head=4, pe_var=0.1,
                n_layer_icl=a.n_layer_icl,
                kernel=a.kernel,
                n_categories=2,
                pe_dim=self.k_feat,
                lap_weight=1.0,
                pe_weight=1.0,
                icl_weight=1.0,
                use_ff=True,
                icl_type=a.icl_type,
                use_cf=getattr(a, 'use_cf', False),
                device=self.device
            )
            try:
                m.to(self.device)
            except Exception:
                pass
            self.base_model = m
        else:
            print("WARNING: Using Dummy Base Model (Real model not found)")
            self.base_model = DummyBaseModel(self.device, current_raw_dim, self.k_feat)

    def load_data(self, epoch=0, force=False):
        data_dir = getattr(self.args, 'data_dir', './cached_data')

        # PATH 1: IMAGE DATA
        if self.is_image_task and IMAGE_DATA_AVAILABLE:
            image_dir = getattr(self.args, 'dataset_path', getattr(self.args, 'image_dir', None))
            raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev = \
                get_or_generate_data_image(
                    epoch=epoch,
                    batch_size=self.batch_size,
                    n_samples=self.n_samples,
                    scale_rbf=self.scale_rbf,
                    k_nn=getattr(self.args, 'k_nn', 10),
                    device=self.device,
                    label_percent=self.label_percent,
                    context_size=self.context_size,
                    k_feat=self.k_feat,
                    data_dir=data_dir,
                    image_dir=image_dir,
                    force=force,
                    downsample_size=getattr(self.args, 'downsample_size', 32),
                    scale_factor=getattr(self.args, 'scale_factor', 1.0),
                    pixel_scale_factor=getattr(self.args, 'pixel_scale_factor', None),
                    args=self.args
                )
            if getattr(self.args, 'normalize_features', False):
                raw_data = F.normalize(raw_data, p=2, dim=-1)
            # update raw dim dynamically
            actual_dim = raw_data.shape[-1]
            if actual_dim != self.raw_dim:
                self.raw_dim = actual_dim
                self.args.raw_dim = actual_dim

        # PATH 2: PRODUCT MANIFOLD
        elif PRODUCT_MANIFOLD_AVAILABLE and get_or_generate_data_product is not None:
            prod_out = get_or_generate_data_product(
                manifold_list=self.manifold_list,
                epoch=epoch,
                batch_size=self.batch_size,
                n_samples=self.n_samples,
                scale_rbf=self.scale_rbf,
                k_nn=6,
                device=self.device,
                label_percent=self.label_percent,
                context_size=self.context_size,
                k_feat=self.k_feat,
                data_dir=data_dir,
                force=force,
                prod_threshold=3.5,
                target_ratio=None,
                random_permute=True,
                args=self.args
            )
            raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev = prod_out

        # PATH 3: FALLBACK
        else:
            raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev = \
                get_or_generate_data_fallback(
                    epoch=epoch,
                    batch_size=self.batch_size,
                    n_samples=self.n_samples,
                    scale_rbf=self.scale_rbf,
                    k_nn=6,
                    device=self.device,
                    label_percent=self.label_percent,
                    context_size=self.context_size,
                    k_feat=self.k_feat,
                    data_dir=data_dir,
                    force=force,
                )

        return {
            'raw_data': raw_data,
            'real_lap': real_lap,
            'labels': labels_tensor,
            'real_adj': real_adj,
            'labeled_indices': labeled_indices,
            'context_indices': context_indices,
            'query_indices': query_indices,
            'real_ev': real_ev
        }

    # ---------------- arch6: Lap + PE + ICL ----------------
    def arch6_train_step(self, data, epoch):
        params = list(self.base_model.lap_model.parameters())
        try:
            params += list(self.base_model.pe_model.parameters())
        except Exception:
            pass
        try:
            params += list(self.base_model.icl_tf.parameters())
        except Exception:
            pass

        if not hasattr(self, 'arch6_optimizer') or self.arch6_optimizer is None:
            self.arch6_optimizer = optim.Adam(params, lr=getattr(self.args, 'arch6_lr', 1e-4))

        raw = data['raw_data'].to(self.device)
        labels = data['labels'].to(self.device)
        labeled_indices = data['labeled_indices'].to(self.device)
        context_indices = data['context_indices'].to(self.device)
        query_indices = data['query_indices'].to(self.device)

        Z_lap_out, Z_pe_out = self.base_model.forward(raw)
        pe_features = Z_pe_out[:, :, -self.k_feat:]
        pe_norm = pe_features / (torch.norm(pe_features, p=2, dim=2, keepdim=True) + 1e-8)

        icl_total_loss, context_loss, icl_query_loss, icl_query_acc, pred_labels = \
            self.base_model.icl_tf.train_step(pe_features=pe_norm, labels=labels, labeled_indices=labeled_indices, context_indices=context_indices, query_indices=query_indices)

        self.arch6_optimizer.zero_grad()
        try:
            icl_total_loss.backward()
        except Exception:
            pass
        self.arch6_optimizer.step()
        return float(icl_total_loss.item() if torch.is_tensor(icl_total_loss) else 0.0), float(icl_query_acc.item() if torch.is_tensor(icl_query_acc) else icl_query_acc)

    def arch6_test_step(self, data):
        with torch.no_grad():
            raw = data['raw_data'].to(self.device)
            labels = data['labels'].to(self.device)
            labeled_indices = data['labeled_indices'].to(self.device)
            context_indices = data['context_indices'].to(self.device)
            query_indices = data['query_indices'].to(self.device)

            Z_lap_out, Z_pe_out = self.base_model.forward(raw)
            pe_features = Z_pe_out[:, :, -self.k_feat:]
            pe_norm = pe_features / (torch.norm(pe_features, p=2, dim=2, keepdim=True) + 1e-8)

            icl_total_loss, context_loss, icl_query_loss, icl_query_acc, pred_labels = \
                self.base_model.icl_tf.train_step(pe_features=pe_norm, labels=labels, labeled_indices=labeled_indices, context_indices=context_indices, query_indices=query_indices)
            return float(icl_query_acc.item() if torch.is_tensor(icl_query_acc) else icl_query_acc)

    # Train loop for arch6 only
    def train_architecture(self, arch_name, n_epochs, start_epoch=0):
        if arch_name != '6_Raw_RBF_E_ICL':
            raise ValueError('Only arch6 is supported in this runner')
        actual_epoch_start = start_epoch
        actual_epoch_end = start_epoch + n_epochs
        print(f"\n=== Training {arch_name} epochs [{actual_epoch_start} .. {actual_epoch_end-1}] ===")
        self.build_base_model()
        for e_idx, epoch in enumerate(range(actual_epoch_start, actual_epoch_end)):
            data = self.load_data(epoch=epoch, force=False)
            if data['context_indices'] is None or data['query_indices'] is None:
                n_l = data['labeled_indices'].size(1)
                ctx_len = min(self.context_size, max(1, n_l - 1))
                data['context_indices'] = torch.arange(ctx_len, device=self.device).unsqueeze(0).repeat(self.batch_size, 1)
                q_len = min(2, n_l - ctx_len)
                data['query_indices'] = torch.arange(q_len, device=self.device).unsqueeze(0).repeat(self.batch_size, 1)
            try:
                loss_val, acc_val = self.arch6_train_step(data, epoch)
            except Exception as e:
                print(f"  Training step error at epoch {epoch}: {e}")
                traceback.print_exc()
                loss_val, acc_val = 0.0, 0.0
            if (e_idx + 1) % 1 == 0 or e_idx == 0:
                print(f"  Epoch {epoch+1}/{actual_epoch_end}: loss={loss_val:.4f}, acc={acc_val:.4f}")

        try:
            base_state = {k: v.cpu() for k, v in self.base_model.state_dict().items()}
        except Exception:
            base_state = self.base_model.state_dict()
        self.trained_states[arch_name] = {'base_state': base_state}
        print(f"Saved trained state for {arch_name}")

    def sample_context_and_query(self, labeled_indices, sample_ctx, query_count):
        batch_b, n_labeled = labeled_indices.shape
        device = labeled_indices.device
        sample_ctx = min(sample_ctx, max(1, n_labeled - 1))
        ctx_pos = torch.stack([torch.randperm(n_labeled, device=device)[:sample_ctx] for _ in range(batch_b)], dim=0)
        def make_q(row):
            perm = torch.randperm(n_labeled, device=device)
            if sample_ctx + query_count <= n_labeled:
                return perm[sample_ctx: sample_ctx + query_count]
            else:
                part1 = perm[sample_ctx:]
                need = sample_ctx + query_count - n_labeled
                part2 = torch.randperm(n_labeled, device=device)[:need]
                return torch.cat([part1, part2], dim=0)
        q_pos = torch.stack([make_q(i) for i in range(batch_b)], dim=0)
        return ctx_pos, q_pos

    def test_architectures(self, architectures, n_test_samples=10, context_sizes=None):
        if context_sizes is None:
            context_sizes = [self.context_size]
        results = {cs: {k: [] for k in architectures.keys()} for cs in context_sizes}
        for arch_name, (train_fn, test_fn) in architectures.items():
            print(f"\n>>> Testing arch: {arch_name}")
            if arch_name not in self.trained_states:
                print(f"  No trained state for {arch_name} — skipping")
                continue
            self.build_base_model()
            try:
                self.base_model.load_state_dict(self.trained_states[arch_name]['base_state'])
            except Exception:
                pass
            self.base_model.eval()
            for cs in context_sizes:
                print(f"  - context size for eval: {cs}")
                for t in range(n_test_samples):
                    data = self.load_data(epoch=100000 + t, force=False)
                    labeled_indices = data['labeled_indices']
                    batch_b, n_labeled = labeled_indices.shape
                    orig_q = data.get('query_indices', None)
                    query_count = orig_q.size(1) if (orig_q is not None and orig_q.dim() == 2) else max(1, n_labeled - min(cs, n_labeled - 1))
                    ctx_pos, q_pos = self.sample_context_and_query(labeled_indices, cs, query_count)
                    data['context_indices'] = ctx_pos
                    data['query_indices'] = q_pos
                    try:
                        acc = self.arch6_test_step(data)
                    except Exception as e:
                        print(f"    Test error: {e}")
                        traceback.print_exc()
                        acc = 0.0
                    results[cs][arch_name].append(float(acc))
                arr = np.array(results[cs][arch_name], dtype=np.float32)
                if arr.size > 0:
                    print(f"    after {n_test_samples} runs -> mean: {arr.mean():.4f}, std: {arr.std():.4f}")
        return results

# ---------------- main ----------------

def main():
    parser = argparse.ArgumentParser(description="Arch runner (arch6 only) with Image support")
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=200)
    parser.add_argument("--raw_dim", type=int, default=512, help="Initialized raw dim (will update for VGG)")
    parser.add_argument("--k_feat", type=int, default=4)
    parser.add_argument("--scale_rbf", type=float, default=10.0)
    parser.add_argument("--label_percent", type=int, default=50)
    parser.add_argument("--context_size", type=int, default=10)
    parser.add_argument("--n_layer_icl", type=int, default=2)
    parser.add_argument("--kernel", type=str, default='linear')
    parser.add_argument("--icl_type", type=int, default=2)
    parser.add_argument("--manifold_list", type=str, default="image_data")
    parser.add_argument("--data_dir", type=str, default="./cached_data")
    parser.add_argument("--image_dir", type=str, default="/cwork/jf381/data/icl_jay/imagenet100")
    parser.add_argument("--n_train_epochs", type=int, default=500)
    parser.add_argument("--n_test_samples", type=int, default=10)
    parser.add_argument("--test_context_sizes", type=str, default="3,5,10,15,20,40,80")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default="./arch_results")
    parser.add_argument("--use_vgg_features", action='store_true', default=True)
    parser.add_argument("--normalize_features", action='store_true', default=True)
    parser.add_argument("--vgg_level", type=int, default=29)
    parser.add_argument("--slurm_all", type=int, default=1)
    parser.add_argument("--slurm_id", type=int, default=-1)
    args = parser.parse_args()

    n_total = args.n_train_epochs
    slurm_all = max(1, args.slurm_all)
    slurm_id = args.slurm_id
    if slurm_id == -1:
        start_epoch = 0
        end_epoch = n_total
    else:
        if slurm_id < 0 or slurm_id >= slurm_all:
            raise ValueError("slurm_id out of range")
        base = n_total // slurm_all
        rem = n_total % slurm_all
        start_epoch = slurm_id * base + min(slurm_id, rem)
        end_epoch = start_epoch + base + (1 if slurm_id < rem else 0)
        start_epoch = max(0, start_epoch)
        end_epoch = min(n_total, end_epoch)

    n_epochs_for_job = max(0, end_epoch - start_epoch)
    print(f"Total epochs: {n_total}, slurm_all={slurm_all}, slurm_id={slurm_id}, assigned epochs [{start_epoch}..{end_epoch-1}] (count={n_epochs_for_job})")

    set_seed(args.seed)
    test_context_sizes = [int(x.strip()) for x in args.test_context_sizes.split(",") if x.strip()]
    os.makedirs(args.save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    tester = ArchitectureTester(args)

    architectures = {
        '6_Raw_RBF_E_ICL': (tester.arch6_train_step, tester.arch6_test_step),
    }

    # Train arch6
    if n_epochs_for_job <= 0:
        print("No epochs assigned to this job, skipping training.")
    else:
        tester.train_architecture('6_Raw_RBF_E_ICL', n_epochs_for_job, start_epoch=start_epoch)

    # Test
    test_results = tester.test_architectures(architectures, n_test_samples=args.n_test_samples, context_sizes=test_context_sizes)
    out = {
        'args': vars(args),
        'test_results': test_results
    }
    out_file = os.path.join(args.save_dir, f"arch_results_{timestamp}.json")
    try:
        with open(out_file, 'w') as f:
            json.dump(out, f, indent=2)
        print(f"Saved results to {out_file}")
    except Exception as e:
        print(f"Could not save results json: {e}")

if __name__ == "__main__":
    main()
