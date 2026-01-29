#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
arch_runner_swissroll_all_archs.py

包含 1,2,3,5,6 架构的 train/test fallback 实现，使用 Swiss-roll 数据生成。
在缺少 joint_model / train_end2end_new 时使用 DummyBaseModel 来确保可运行。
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

# Try to import real modules (optional)

from joint_model import EndToEndLapPEICLTransformer  # type: ignore
REAL_BASE_AVAILABLE = True

try:
    from train_end2end_new import train_end_to_end_lap_pe_icl, test_end_to_end_lap_pe_icl_only  # type: ignore
    COMMON_TRAIN_AVAILABLE = True
except Exception:
    COMMON_TRAIN_AVAILABLE = False
    train_end_to_end_lap_pe_icl = None  # type: ignore
    test_end_to_end_lap_pe_icl_only = None  # type: ignore

# ---------------- Dummy base model fallback ----------------
class DummyICL:
    def __init__(self, device):
        self.device = device
    def train_step(self, pe_features, labels, labeled_indices, context_indices, query_indices):
        # return (loss, context_loss, query_loss, accuracy, pred_labels)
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
        # produce features; last k_feat dims as RBF-like features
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

# ---------------- Swiss-roll and graph utilities ----------------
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

def random_data_to_adjacency(data, scale=4):
    B, n, d = data.shape
    norms = torch.norm(data, p=2, dim=2)**2
    euclidean_distances = norms[:,:,None] + norms[:,None,:] - 2 * torch.einsum('Bni,Bmi->Bnm', (data, data))
    inv_rbf_distances = torch.exp(-scale * euclidean_distances)
    return inv_rbf_distances

def smallest_k_indices(inv_distance_matrix, k):
    n = inv_distance_matrix.size(0)
    m = inv_distance_matrix.clone()
    m.fill_diagonal_(-1.0)
    indices = torch.topk(m, k, dim=-1).indices
    return indices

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
    idx_topk = smallest_k_indices(A_rbf, k_nn)
    adjacency = torch.zeros((n_samples, n_samples), device=device)
    for i in range(n_samples):
        for j in idx_topk[i]:
            adjacency[i, j] = A_rbf[i, j]
            adjacency[j, i] = A_rbf[j, i]
    deg = adjacency.sum(dim=1)
    deg[deg < 1e-10] = 1e-10
    D_inv_sqrt = torch.diag(deg.pow(-0.5))
    L = torch.eye(n_samples, device=device) - D_inv_sqrt @ adjacency @ D_inv_sqrt
    labels = (t0[0] < torch.median(t0[0])).long().cpu().numpy()
    xyz = data3d[0].cpu().numpy()
    return L, xyz, labels, adjacency.cpu().numpy()

def generate_weighted_swiss_roll_graph(n_samples=100, scale=10, k=6, seed=5, return_extra=False, model=None, use_predicted_laplacian=False, k_feat=4, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    _np.random.seed(seed)
    t, a = gen_random_data(1, n_samples, type='swissroll')
    z_coords = torch.ones((1, n_samples, 1))
    a_translated = torch.cat([a, z_coords], dim=2)
    scale_factor = _np.random.uniform(0.02, 0.1)
    a_translated[:, :, :2] = a_translated[:, :, :2] * scale_factor
    theta = _np.random.uniform(0, 2 * _np.pi)
    rotation_matrix = torch.tensor([
        [_np.cos(theta), -_np.sin(theta), 0],
        [_np.sin(theta),  _np.cos(theta), 0],
        [0, 0, 1]
    ], dtype=torch.float32)
    a_rotated = torch.matmul(a_translated, rotation_matrix)
    translation_x = _np.random.uniform(-1, 1)
    translation_y = _np.random.uniform(-1, 1)
    translation = torch.tensor([[[translation_x, translation_y, 0]]], dtype=torch.float32)
    a_translated = a_rotated + translation
    inv_distances = random_data_to_adjacency(a_translated[:, :, :2], scale=scale)
    knn_indices = smallest_k_indices(inv_distances[0, :, :], k)
    adj = torch.zeros((n_samples, n_samples), dtype=torch.float32)
    for i in range(knn_indices.shape[0]):
        for j in knn_indices[i, :]:
            if j < n_samples:
                weight = inv_distances[0, i, j].item()
                adj[i, j] = weight
                adj[j, i] = weight
    degree = torch.sum(adj, dim=1)
    degree[degree == 0] = 1.0
    D_inv_sqrt = torch.diag(degree.pow(-0.5))
    L_test = torch.eye(adj.size(0)) - D_inv_sqrt @ adj @ D_inv_sqrt
    target_eigenvals, target_ev_torch = torch.linalg.eigh(L_test)
    target_ev = target_ev_torch.cpu().numpy()
    if return_extra:
        data = a_translated[0].cpu().numpy()
        labels = _np.where(t[0].cpu().numpy() < _np.median(t[0].cpu().numpy()), 1, -1)
        return t, a_translated, adj, L_test, target_eigenvals, target_ev
    else:
        return adj, L_test, target_eigenvals, target_ev

def generate_in_context_swiss_roll_graphs(Z, batch_size, n_samples, k_values, max_edges, noise=0.0, base_seed=0, k_feat=4, label_percent=100, context_size=0, model=None, use_exact_ev=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert 0 < label_percent <= 100
    n_labeled = int(n_samples * label_percent / 100)
    assert context_size < n_labeled, "context_size must be less than n_labeled"
    if isinstance(k_values, int):
        k_values = [k_values]
    embedding = torch.zeros([batch_size, n_samples, k_feat], device=device)
    labeled_indices = torch.stack([torch.randperm(n_samples)[:n_labeled] for _ in range(batch_size)], dim=0).to(device)
    for i in range(batch_size):
        seed = base_seed + i
        adj, L_test, eigenvals, eigenvecs = generate_weighted_swiss_roll_graph(n_samples=n_samples, scale=10, k=k_values[0], seed=seed, k_feat=k_feat)
        eigenvecs_selected = eigenvecs[:, :k_feat]
        row_norms = _np.linalg.norm(eigenvecs_selected, axis=1, keepdims=True) + 1e-10
        eigenvecs_selected = eigenvecs_selected / row_norms
        eigenvecs_selected = torch.from_numpy(eigenvecs_selected).float().to(device)
        embedding[i, :, :] = eigenvecs_selected
    t, data = gen_random_data(batch_size, n_samples, type='swissroll')
    data = data.to(device)
    labels = torch.from_numpy((t.cpu().numpy() < _np.median(t.cpu().numpy())).astype(np.int64)).to(device)
    context_indices = torch.stack([torch.randperm(n_labeled)[:context_size] for _ in range(batch_size)], dim=0).to(device)
    all_indices = torch.arange(n_labeled).expand(batch_size, n_labeled).to(device)
    mask = torch.zeros(batch_size, n_labeled, dtype=torch.bool).to(device)
    for i in range(batch_size):
        mask[i].scatter_(0, context_indices[i], True)
    query_indices = all_indices[~mask].view(batch_size, n_labeled - context_size).to(device)
    return embedding, labels, labeled_indices, context_indices, query_indices

def get_or_generate_data(epoch, batch_size, n_samples, scale_rbf, k_nn, device, label_percent, context_size, k_feat, data_dir="./cached_data", force=False):
    os.makedirs(data_dir, exist_ok=True)
    file_path = os.path.join(data_dir, f"data_epoch_{epoch}.pt")
    if (n_samples == 1000):
        file_path = os.path.join(data_dir, f"data_epoch_{epoch}_n_samples_1000.pt")
    # import pdb
    # pdb.set_trace()
    if (not force) and os.path.exists(file_path):
        try:
            cached = torch.load(file_path)
            return (
                cached['raw_data'],
                cached['real_lap'],
                cached['labels_tensor'],
                cached['real_adj'],
                cached['labeled_indices'],
                cached['context_indices'],
                cached['query_indices'],
                cached['real_ev']
            )
        except Exception:
            pass
    raw_data_batch = []
    real_lap_batch = []
    labels_batch = []
    adjacency_batch = []
    for b in range(batch_size):
        L_true, xyz, labels_np, adjacency = generate_small_swiss_roll_in_3d(
            n_samples=n_samples,
            scale_rbf=scale_rbf,
            k_nn=k_nn,
            seed=epoch*batch_size + b,
            device=device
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
    context_positions = torch.stack([torch.randperm(n_labeled)[:min(context_size, n_labeled-1)] for _ in range(batch_size)], dim=0).to(device)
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
    Z = torch.zeros([batch_size, n_samples, 2 * n_samples + k_feat], device=device)
    max_edges = n_samples * 6
    embedding_, labels_ic, labeled_indices_ic, context_positions_ic, query_positions_ic = generate_in_context_swiss_roll_graphs(
        Z=Z,
        batch_size=batch_size,
        n_samples=n_samples,
        k_values=6,
        max_edges=max_edges,
        base_seed=epoch*batch_size,
        k_feat=k_feat,
        label_percent=label_percent,
        context_size=context_positions.size(1),
        model=None,
        use_exact_ev=True
    )
    cached_data = {
        'raw_data': raw_data,
        'real_lap': real_lap,
        'labels_tensor': labels_tensor,
        'real_adj': real_adj,
        'labeled_indices': labeled_indices,
        'context_indices': context_positions_ic,
        'query_indices': query_positions_ic,
        'real_ev': real_ev
    }
    try:
        torch.save(cached_data, file_path)
    except Exception:
        pass
    return raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_positions_ic, query_positions_ic, real_ev

# ---------------- ArchitectureTester including arch2/3/5/6 fallbacks ----------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def try_call_train_fn(fn, *args, **kwargs):
    tried = []
    candidates = [
        (args, kwargs),
        ((args[0], args[1], args[2], kwargs.get('args'), kwargs.get('device')), {}),
        ((args[0], args[1], kwargs.get('args'), kwargs.get('device')), {}),
        ((args[0], args[1], args[2]), {}),
        ((args[0], args[1]), {}),
    ]
    for a, k in candidates:
        try:
            out = fn(*a, **k)
            return True, out
        except TypeError as e:
            tried.append(str(e))
            continue
        except Exception:
            raise
    return False, (False, tried)

def try_call_test_fn(fn, *args, **kwargs):
    candidates = [
        (args, kwargs),
        ((args[0], args[1], kwargs.get('args'), kwargs.get('device')), {}),
        ((args[0], args[1], kwargs.get('args')), {}),
        ((args[0], args[1]), {}),
    ]
    for a, k in candidates:
        try:
            out = fn(*a, **k)
            return True, out
        except TypeError:
            continue
        except Exception:
            raise
    return False, None

class ArchitectureTester:
    def __init__(self, args, device=None):
        self.args = args
        self.device = torch.device("cuda")
        self.n_samples = args.n_samples
        self.batch_size = args.batch_size
        self.raw_dim = args.raw_dim
        self.k_feat = args.k_feat
        self.scale_rbf = args.scale_rbf
        self.label_percent = args.label_percent
        self.context_size = args.context_size
        self.manifold_list = args.manifold_list.split(',') if args.manifold_list else ['swiss_roll']
        self.base_model = None
        self.classifiers = {}
        self.optimizers = {}
        self.trained_states = {}
        print(f"Device: {self.device}; preset training context_size: {self.context_size}")
        # self.k_feat = 204
    def build_base_model(self):
        a = self.args
        if REAL_BASE_AVAILABLE and EndToEndLapPEICLTransformer is not None:
            m = EndToEndLapPEICLTransformer(
                n_samples=self.n_samples,
                raw_dim=self.raw_dim,
                lap_n_layer=4, lap_n_head=2, lap_var=0.1,
                pe_n_layer=6, pe_n_head=4, pe_var=0.1,
                n_layer_icl=a.n_layer_icl,
                kernel=a.kernel,
                n_categories=2,
                pe_dim=self.k_feat,
                lap_weight=1.0,
                pe_weight=1.0,
                icl_weight=1.0,
                use_ff=hasattr(a, 'use_ff') and a.use_ff,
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
            self.base_model = DummyBaseModel(self.device, self.raw_dim, self.k_feat)
        self.classifiers = {}
        self.optimizers = {}

    def load_data(self, epoch=0, force=False):
        raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev = \
            get_or_generate_data(
                epoch=epoch,
                batch_size=self.batch_size,
                n_samples=self.n_samples,
                scale_rbf=self.scale_rbf,
                k_nn=6,
                device=self.device,
                label_percent=self.label_percent,
                context_size=self.context_size,
                k_feat=self.k_feat,
                data_dir=getattr(self.args, 'data_dir', './cached_data'),
                force=force,
            )

        # 生成相同的随机索引
        # perm_y = torch.randperm(raw_data.size(-2))
        # perm_x = torch.randperm(raw_data.size(-1))
        # import pdb
        # pdb.set_trace()
        idx = torch.randperm(raw_data.size(1))  # 生成随机索引 (0 ~ B-1)
        raw_data = raw_data[:,idx]
        labels_tensor = labels_tensor[:,idx]

        # 对最后两个维度一起打乱（相同方式）
        # raw_data = raw_data[..., perm_y, :]
        # raw_data = raw_data[..., :, perm_x]
        # labels_tensor = labels_tensor[..., perm_y, :]
        # labels_tensor = labels_tensor[..., :, perm_x]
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

    def init_classifier(self, arch_name, input_dim, lr=1e-3):
        if arch_name not in self.classifiers:
            clf = nn.Sequential(
                nn.Linear(4, 32),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(32, 2)
            ).to(self.device)
            self.classifiers[arch_name] = clf
            self.optimizers[arch_name] = optim.Adam(clf.parameters(), lr=lr)

    def freeze_all(self):
        for p in self.base_model.parameters():
            p.requires_grad = False

    def unfreeze_all(self):
        for p in self.base_model.parameters():
            p.requires_grad = True

    def compute_loss_and_accuracy(self, logits, labels, labeled_indices, context_indices, query_indices):
        batch_size = labels.size(0)
        batch_idx = torch.arange(batch_size, device=self.device).unsqueeze(1)
        labeled_labels = labels.gather(1, labeled_indices)
        context_labels = labeled_labels.gather(1, context_indices)
        query_labels = labeled_labels.gather(1, query_indices)
        context_logits = logits[batch_idx, context_indices]
        query_logits = logits[batch_idx, query_indices]
        context_loss = F.cross_entropy(context_logits.reshape(-1, 2), context_labels.reshape(-1))
        query_loss = F.cross_entropy(query_logits.reshape(-1, 2), query_labels.reshape(-1))
        total_loss = context_loss + query_loss
        query_pred = query_logits.argmax(dim=2)
        accuracy = (query_pred == query_labels).float().mean()
        return total_loss, float(accuracy.item())

    # arch1
    def arch1_train_step(self, data):
        arch_name = '1_Raw_Linear'
        self.init_classifier(arch_name, self.raw_dim, lr=1e-3)
        opt = self.optimizers[arch_name]
        raw_data = data['raw_data']
        # raw_data = raw_data * 0
        labels = data['labels']
        labeled_indices = data['labeled_indices']
        context_indices = data['context_indices']
        query_indices = data['query_indices']
        labeled_raw = raw_data.gather(1, labeled_indices.unsqueeze(-1).expand(-1, -1, self.raw_dim))
        # print(labeled_raw.shape)
        logits = self.classifiers[arch_name](labeled_raw)
        loss, acc = self.compute_loss_and_accuracy(logits, labels, labeled_indices, context_indices, query_indices)
        opt.zero_grad()
        loss.backward()
        opt.step()
        return float(loss.item()), float(acc)

    def arch1_test_step(self, data):
        with torch.no_grad():
            arch_name = '1_Raw_Linear'
            if arch_name not in self.classifiers:
                return 0.0
            raw_data = data['raw_data']
            labels = data['labels']
            labeled_indices = data['labeled_indices']
            query_indices = data['query_indices']
            labeled_raw = raw_data.gather(1, labeled_indices.unsqueeze(-1).expand(-1, -1, self.raw_dim))
            logits = self.classifiers[arch_name](labeled_raw)
            batch_idx = torch.arange(labels.size(0), device=self.device).unsqueeze(1)
            query_logits = logits[batch_idx, query_indices]
            labeled_labels = labels.gather(1, labeled_indices)
            query_labels = labeled_labels.gather(1, query_indices)
            print(logits.shape)
            pred = query_logits.argmax(dim=2)
            return float((pred == query_labels).float().mean())

    # arch2: Lap -> RBF features -> linear classifier
    def arch2_train_step(self, data,epoch):
        arch_name = '2_Raw_RBF_Linear'
        self.init_classifier(arch_name, 204, lr=1e-4)
        if not hasattr(self, 'arch2_optimizer') or self.arch2_optimizer is None:
            self.arch2_optimizer = optim.Adam([
                    {'params': self.base_model.lap_model.parameters(), 'lr': 0.5e-4},
                    {'params': self.classifiers[arch_name].parameters(), 'lr': 0.5e-4}
                ])
        raw = data['raw_data']
        labels = data['labels']
        labeled_indices = data['labeled_indices']
        context_indices = data['context_indices']
        query_indices = data['query_indices']
        # print(labels)
        # raw = raw * 0

        # 假設 raw 是原始 input tensor，你想檢查它是否影響 loss
        # 1) 建立一個 leaf tensor（不改變 raw 的值，但確保它是可求導的 leaf）
        raw_input = raw.clone().detach().requires_grad_(True)
        # raw_input = 0 * raw_input
        # 2) forward 使用這個 raw_input（注意不要在 base_model 內部 detach 掉任何東西）
        Z_lap_out, _ = self.base_model.forward(raw_input)

        # 3) （選用）保留中間節點 grad 方便檢查
        Z_lap_out.retain_grad()

        # 4) 你原先的處理（gather、slice 等）
        rbf_features = Z_lap_out[:, :, :]
        labeled_rbf = rbf_features.gather(1, labeled_indices.unsqueeze(-1).expand(-1, -1, 204))
        # import pdb
        # pdb.set_trace()
        if epoch < 500:
            labeled_rbf = labeled_rbf[:, :, 100:200]
        elif epoch < 1000:
            labeled_rbf = labeled_rbf[:, :, 100:200] + labeled_rbf[:, :, 0:100]
        else:
            labeled_rbf = labeled_rbf[:, :, 100:200]

        logits = self.classifiers[arch_name](labeled_rbf)
        loss, acc = self.compute_loss_and_accuracy(logits, labels, labeled_indices, context_indices, query_indices)

        # 6) 檢查梯度

        # print("==== pre-backward flags ====")
        # print("raw_input.requires_grad:", raw_input.requires_grad)
        # print("Z_lap_out.requires_grad:", Z_lap_out.requires_grad)
        # print("labeled_rbf.requires_grad:", labeled_rbf.requires_grad)
        # print("logits.requires_grad:", logits.requires_grad)

        # # 檢查 loss 對 logits / labeled_rbf / Z_lap_out 的 autograd 依賴（allow_unused 方便檢查）
        g_logits = torch.autograd.grad(loss, logits, retain_graph=True, allow_unused=True)[0]
        g_lab    = torch.autograd.grad(loss, labeled_rbf, retain_graph=True, allow_unused=True)[0]
        g_Z      = torch.autograd.grad(loss, Z_lap_out, retain_graph=True, allow_unused=True)[0]
        g_raw      = torch.autograd.grad(loss, raw_input, retain_graph=True, allow_unused=True)[0]
        # print("grad on logits:", None if g_logits is None else g_logits.abs().max().item())
        # print("grad on labeled_rbf:", None if g_lab is None else g_lab.abs().max().item())
        # print("grad on Z_lap_out:", None if g_Z is None else g_Z.abs().max().item())
        # print("grad on g_raw:", None if g_raw is None else g_raw.abs().max().item())

        # print("after backward: raw_input.grad max:", None if raw_input.grad is None else raw_input.grad.abs().max().item())
        # # 若你 retain_grad() 過 Z_lap_out:
        # print("after backward: Z_lap_out.grad max:", None if (hasattr(Z_lap_out,'grad') and Z_lap_out.grad is not None) else "None")

        # 5) backward
        self.arch2_optimizer.zero_grad()
        loss.backward()

        # 也檢查中間輸出（若你呼叫了 retain_grad）
        if hasattr(Z_lap_out, "grad"):
            if Z_lap_out.grad is None:
                print("Z_lap_out.grad is None")
            else:
                print(Z_lap_out.grad.abs().max())


        self.arch2_optimizer.step()
        return float(loss.item()), float(acc)

    def arch2_test_step(self, data):
        with torch.no_grad():
            arch_name = '2_Raw_RBF_Linear'
            if arch_name not in self.classifiers:
                return 0.0
            raw = data['raw_data']
            labels = data['labels']
            labeled_indices = data['labeled_indices']
            query_indices = data['query_indices']
            Z_lap_out, _ = self.base_model.forward(raw)
            rbf_features = Z_lap_out[:, :, -self.k_feat:]
            labeled_rbf = rbf_features.gather(1, labeled_indices.unsqueeze(-1).expand(-1, -1, self.k_feat))
            logits = self.classifiers[arch_name](labeled_rbf)
            batch_idx = torch.arange(labels.size(0), device=self.device).unsqueeze(1)
            query_logits = logits[batch_idx, query_indices]
            labeled_labels = labels.gather(1, labeled_indices)
            query_labels = labeled_labels.gather(1, query_indices)
            pred = query_logits.argmax(dim=2)
            return float((pred == query_labels).float().mean())

    # arch3: Lap + PE -> linear classifier on normalized PE
    def arch3_train_step(self, data,epoch=0):
        arch_name = '3_Raw_RBF_E_Linear'
        self.init_classifier(arch_name, self.k_feat, lr=1e-4)
        if not hasattr(self, 'arch3_optimizer') or self.arch3_optimizer is None:
            self.arch3_optimizer = optim.Adam(list(self.base_model.lap_model.parameters()) + list(self.base_model.pe_model.parameters()) + list(self.classifiers[arch_name].parameters()), lr=0.5e-4)
        raw = data['raw_data']
        labels = data['labels']
        labeled_indices = data['labeled_indices']
        context_indices = data['context_indices']
        query_indices = data['query_indices']
        raw = raw.to(self.device)
        labels = labels.to(self.device)
        labeled_indices = labeled_indices.to(self.device)
        context_indices = context_indices.to(self.device)
        query_indices = query_indices.to(self.device)
        Z_lap_out, Z_pe_out = self.base_model.forward(raw)
        pe_features = Z_pe_out[:, :, -self.k_feat:]
        pe_norm = pe_features / (torch.norm(pe_features, p=2, dim=2, keepdim=True) + 1e-8)
        labeled_pe = pe_norm.gather(1, labeled_indices.unsqueeze(-1).expand(-1, -1, self.k_feat))
        logits = self.classifiers[arch_name](labeled_pe)
        loss, acc = self.compute_loss_and_accuracy(logits, labels, labeled_indices, context_indices, query_indices)
        self.arch3_optimizer.zero_grad()
        loss.backward()
        self.arch3_optimizer.step()
        return float(loss.item()), float(acc)

    def arch3_test_step(self, data):
        with torch.no_grad():
            arch_name = '3_Raw_RBF_E_Linear'
            if arch_name not in self.classifiers:
                return 0.0
            raw = data['raw_data']
            labels = data['labels']
            labeled_indices = data['labeled_indices']
            query_indices = data['query_indices']
            Z_lap_out, Z_pe_out = self.base_model.forward(raw)
            pe_features = Z_pe_out[:, :, -self.k_feat:]
            pe_norm = pe_features / (torch.norm(pe_features, p=2, dim=2, keepdim=True) + 1e-8)
            labeled_pe = pe_norm.gather(1, labeled_indices.unsqueeze(-1).expand(-1, -1, self.k_feat))
            logits = self.classifiers[arch_name](labeled_pe)
            batch_idx = torch.arange(labels.size(0), device=self.device).unsqueeze(1)
            query_logits = logits[batch_idx, query_indices]
            labeled_labels = labels.gather(1, labeled_indices)
            query_labels = labeled_labels.gather(1, query_indices)
            pred = query_logits.argmax(dim=2)
            return float((pred == query_labels).float().mean())

    # arch5: Lap + ICL transformer (train icl_tf)
    def arch5_train_step(self, data):
        if not hasattr(self, 'arch5_optimizer') or self.arch5_optimizer is None:
            self.arch5_optimizer = optim.Adam(list(self.base_model.lap_model.parameters()) + list(self.base_model.icl_tf.__dict__.get('parameters', lambda : [])()), lr=1e-4) \
                if False else None
        # simpler: optimize lap_model + (if icl_tf has parameters) its parameters
        params = list(self.base_model.lap_model.parameters())
        try:
            params += list(self.base_model.icl_tf.parameters())
        except Exception:
            pass
        if not hasattr(self, 'arch5_optimizer') or self.arch5_optimizer is None:
            self.arch5_optimizer = optim.Adam(params, lr=1e-4)
        raw = data['raw_data']
        labels = data['labels']
        labeled_indices = data['labeled_indices']
        context_indices = data['context_indices']
        query_indices = data['query_indices']
        Z_lap_out, _ = self.base_model.forward(raw)
        rbf_features = Z_lap_out[:, :, -self.k_feat:]
        rbf_norm = rbf_features / (torch.norm(rbf_features, p=2, dim=2, keepdim=True) + 1e-8)
        icl_total_loss, context_loss, icl_query_loss, icl_query_acc, pred_labels = \
            self.base_model.icl_tf.train_step(pe_features=rbf_norm, labels=labels, labeled_indices=labeled_indices, context_indices=context_indices, query_indices=query_indices)
        self.arch5_optimizer.zero_grad()
        try:
            icl_total_loss.backward()
        except Exception:
            pass
        self.arch5_optimizer.step()
        return float(icl_total_loss.item() if torch.is_tensor(icl_total_loss) else 0.0), float(icl_query_acc.item() if torch.is_tensor(icl_query_acc) else icl_query_acc)

    def arch5_test_step(self, data):
        with torch.no_grad():
            raw = data['raw_data']
            labels = data['labels']
            labeled_indices = data['labeled_indices']
            context_indices = data['context_indices']
            query_indices = data['query_indices']
            Z_lap_out, _ = self.base_model.forward(raw)
            rbf_features = Z_lap_out[:, :, -self.k_feat:]
            rbf_norm = rbf_features / (torch.norm(rbf_features, p=2, dim=2, keepdim=True) + 1e-8)
            icl_total_loss, context_loss, icl_query_loss, icl_query_acc, pred_labels = \
                self.base_model.icl_tf.train_step(pe_features=rbf_norm, labels=labels, labeled_indices=labeled_indices, context_indices=context_indices, query_indices=query_indices)
            return float(icl_query_acc.item() if torch.is_tensor(icl_query_acc) else icl_query_acc)

    # arch6: Lap + PE + ICL
    def arch6_train_step(self, data,epoch=0):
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
            self.arch6_optimizer = optim.Adam(params, lr=0.5e-4)
        raw = data['raw_data']
        labels = data['labels']
        labeled_indices = data['labeled_indices']
        context_indices = data['context_indices']
        query_indices = data['query_indices']

        raw = raw.to(self.device)
        labels= labels.to(self.device)
        # labels = labels.to(self.device)
        # labeled_indices= labeled_indices.to(self.device)
        # import pdb
        # pdb.set_trace()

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
            raw = data['raw_data']
            labels = data['labels']
            labeled_indices = data['labeled_indices']
            context_indices = data['context_indices']
            query_indices = data['query_indices']
            Z_lap_out, Z_pe_out = self.base_model.forward(raw)
            pe_features = Z_pe_out[:, :, -self.k_feat:]
            pe_norm = pe_features / (torch.norm(pe_features, p=2, dim=2, keepdim=True) + 1e-8)
            icl_total_loss, context_loss, icl_query_loss, icl_query_acc, pred_labels = \
                self.base_model.icl_tf.train_step(pe_features=pe_norm, labels=labels, labeled_indices=labeled_indices, context_indices=context_indices, query_indices=query_indices)
            return float(icl_query_acc.item() if torch.is_tensor(icl_query_acc) else icl_query_acc)

    def train_architecture(self, arch_name, train_fn_wrapper, n_epochs):
        print(f"\n=== Training {arch_name} ===")
        self.build_base_model()
        if arch_name == '1_Raw_Linear':
            self.freeze_all()
            self.init_classifier(arch_name, self.raw_dim, lr=1e-3)
            train_step_fallback = self.arch1_train_step
        elif arch_name == '2_Raw_RBF_Linear':
            self.unfreeze_all()
            if hasattr(self.base_model, 'pe_model'):
                for p in self.base_model.pe_model.parameters():
                    p.requires_grad = False
            if hasattr(self.base_model, 'icl_tf'):
                try:
                    for p in self.base_model.icl_tf.parameters():
                        p.requires_grad = False
                except Exception:
                    pass
            self.init_classifier(arch_name, self.k_feat, lr=1e-4)
            train_step_fallback = self.arch2_train_step
        elif arch_name == '3_Raw_RBF_E_Linear':
            self.unfreeze_all()
            if hasattr(self.base_model, 'icl_tf'):
                try:
                    for p in self.base_model.icl_tf.parameters():
                        p.requires_grad = False
                except Exception:
                    pass
            self.init_classifier(arch_name, self.k_feat, lr=1e-4)
            train_step_fallback = self.arch3_train_step
        elif arch_name == '5_Raw_RBF_ICL':
            self.unfreeze_all()
            if hasattr(self.base_model, 'pe_model'):
                for p in self.base_model.pe_model.parameters():
                    p.requires_grad = False
            train_step_fallback = self.arch5_train_step
        elif arch_name == '6_Raw_RBF_E_ICL':
            self.unfreeze_all()
            train_step_fallback = self.arch6_train_step
        else:
            raise ValueError(f"Unknown arch: {arch_name}")

        for epoch in range(n_epochs):
            data = self.load_data(epoch=epoch, force=False)
            if data['context_indices'] is None or data['query_indices'] is None:
                n_l = data['labeled_indices'].size(1)
                ctx_len = min(self.context_size, max(1, n_l - 1))
                data['context_indices'] = torch.arange(ctx_len, device=self.device).unsqueeze(0).repeat(self.batch_size, 1)
                q_len = min(2, n_l - ctx_len)
                data['query_indices'] = torch.arange(q_len, device=self.device).unsqueeze(0).repeat(self.batch_size, 1)
            try:
                loss_val, acc_val = train_step_fallback(data,epoch)
            except Exception as e:
                print(f"  Training step error: {e}")
                traceback.print_exc()
                loss_val, acc_val = 0.0, 0.0
            if (epoch + 1) % 100 == 0 or epoch == 0:
                print(f"  Epoch {epoch+1}/{n_epochs}: loss={loss_val:.4f}, acc={acc_val:.4f}")

        try:
            base_state = {k: v.cpu() for k, v in self.base_model.state_dict().items()}
        except Exception:
            base_state = self.base_model.state_dict()
        arch_entry = {'base_state': base_state}
        if arch_name in self.classifiers:
            try:
                arch_entry['classifier_state'] = {k: v.cpu() for k, v in self.classifiers[arch_name].state_dict().items()}
            except Exception:
                arch_entry['classifier_state'] = self.classifiers[arch_name].state_dict()
        else:
            arch_entry['classifier_state'] = None
        self.trained_states[arch_name] = arch_entry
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
            if self.trained_states[arch_name].get('classifier_state', None) is not None:
                input_dim = self.raw_dim if arch_name == '1_Raw_Linear' else self.k_feat
                self.init_classifier(arch_name, input_dim)
                try:
                    self.classifiers[arch_name].load_state_dict(self.trained_states[arch_name]['classifier_state'])
                except Exception:
                    pass
            for cs in context_sizes:
                print(f"  - context size for eval: {cs}")
                for t in range(n_test_samples):
                    data = self.load_data(epoch=1000 + t, force=False)
                    labeled_indices = data['labeled_indices']
                    batch_b, n_labeled = labeled_indices.shape
                    orig_q = data.get('query_indices', None)
                    query_count = orig_q.size(1) if (orig_q is not None and orig_q.dim() == 2) else max(1, n_labeled - min(cs, n_labeled - 1))
                    ctx_pos, q_pos = self.sample_context_and_query(labeled_indices, cs, query_count)
                    data['context_indices'] = ctx_pos
                    data['query_indices'] = q_pos
                    try:
                        if test_fn is not None:
                            acc = test_fn(data)
                        else:
                            # choose fallback based on arch_name
                            if arch_name == '1_Raw_Linear':
                                acc = self.arch1_test_step(data)
                            elif arch_name == '2_Raw_RBF_Linear':
                                acc = self.arch2_test_step(data)
                            elif arch_name == '3_Raw_RBF_E_Linear':
                                acc = self.arch3_test_step(data)
                            elif arch_name == '5_Raw_RBF_ICL':
                                acc = self.arch5_test_step(data)
                            elif arch_name == '6_Raw_RBF_E_ICL':
                                acc = self.arch6_test_step(data)
                            else:
                                acc = 0.0
                    except Exception as e:
                        print(f"    Test error: {e}")
                        traceback.print_exc()
                        acc = 0.0
                    results[cs][arch_name].append(float(acc))
                arr = np.array(results[cs][arch_name], dtype=np.float32)
                if arr.size > 0:
                    print(f"    after {n_test_samples} runs -> mean: {arr.mean():.4f}, std: {arr.std():.4f}")
                else:
                    print("    no results collected")
        return results

# ---------------- main ----------------
def main():
    parser = argparse.ArgumentParser(description="Arch runner (all archs) with swiss roll data")
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=200)
    parser.add_argument("--raw_dim", type=int, default=3)
    parser.add_argument("--k_feat", type=int, default=4)
    parser.add_argument("--scale_rbf", type=float, default=10.0)
    parser.add_argument("--label_percent", type=int, default=50)
    parser.add_argument("--context_size", type=int, default=10)
    parser.add_argument("--n_layer_icl", type=int, default=2)
    parser.add_argument("--kernel", type=str, default='rbf')
    parser.add_argument("--icl_type", type=int, default=2)
    parser.add_argument("--manifold_list", type=str, default="swiss_roll")
    parser.add_argument("--n_train_epochs", type=int, default=1000)
    parser.add_argument("--n_test_samples", type=int, default=10)
    parser.add_argument("--test_context_sizes", type=str, default="3,5,10")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default="./arch_results")
    parser.add_argument("--data_dir", type=str, default="./cached_data")
    args = parser.parse_args()

    set_seed(args.seed)
    test_context_sizes = [int(x.strip()) for x in args.test_context_sizes.split(",") if x.strip()]
    os.makedirs(args.save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tester = ArchitectureTester(args)

    architectures = {
        # '3_Raw_RBF_E_Linear': (tester.arch3_train_step, tester.arch3_test_step),
        '6_Raw_RBF_E_ICL': (tester.arch6_train_step, tester.arch6_test_step),
    }

    # Train each arch (rebuild base each time)
    for arch_name in architectures.keys():
        tester.train_architecture(arch_name, None, n_epochs=args.n_train_epochs)

    # Test
    test_results = tester.test_architectures(architectures, n_test_samples=args.n_test_samples, context_sizes=test_context_sizes)

    out = {
        'train_epochs': args.n_train_epochs,
        'test_context_sizes': test_context_sizes,
        'test_results': test_results
    }
    out_file = os.path.join(args.save_dir, f"arch_results_{timestamp}.json")
    with open(out_file, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"Saved results to {out_file}")

if __name__ == "__main__":
    main()
