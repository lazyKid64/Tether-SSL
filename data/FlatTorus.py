import torch
import numpy as np
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def get_or_generate_data_torus(epoch, batch_size, n_samples, scale_rbf, k_nn, device, label_percent, context_size, k_feat, data_dir="./cached_data", force=False):
    """
    Check for cached torus data, or generate new data if it doesn't exist.
    
    Args:
        epoch: Current training epoch
        batch_size: Batch size
        n_samples: Number of points per sample
        scale_rbf: RBF kernel scaling parameter
        k_nn: K nearest neighbors parameter
        device: Computation device
        label_percent: Percentage of labeled points
        context_size: Size of context for in-context learning
        k_feat: Number of eigenvector features to use
        data_dir: Directory for data caching
        force: Whether to force regeneration of data
    
    Returns:
        Tuple of all data tensors and indices:
        (raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev)
    """
    os.makedirs(data_dir, exist_ok=True)
    file_path = os.path.join(data_dir, f"torus_data_epoch_{epoch}.pt")
    print(file_path)
    try:
        if (not force) and os.path.exists(file_path):
            print(f"Loading cached torus data for epoch {epoch}...")
            cached_data = torch.load(file_path)
            return (
                cached_data['raw_data'],
                cached_data['real_lap'],
                cached_data['labels_tensor'],
                cached_data['real_adj'],
                cached_data['labeled_indices'],
                cached_data['context_indices'],
                cached_data['query_indices'],
                cached_data['real_ev']
            )
    except:
        print(f"Re Generating new cone data for epoch {epoch}...")
    print(f"Generating new torus data for epoch {epoch}...")
    
    raw_data_batch = []
    real_lap_batch = []
    labels_batch = []
    adjacency_batch = []
    
    for b in range(batch_size):
        L_true, xyzt, labels_np, adjacency = generate_small_torus_in_3d(
            n_samples=n_samples,
            scale_rbf=scale_rbf,
            k_nn=k_nn,
            seed=epoch*batch_size+b,  
            device=device
        )
        raw_data_batch.append(torch.from_numpy(xyzt).float())
        real_lap_batch.append(L_true)
        labels_batch.append(torch.from_numpy(labels_np))
        adjacency_batch.append(torch.from_numpy(adjacency).float())
    
    raw_data = torch.stack(raw_data_batch, dim=0).to(device)    
    real_lap = torch.stack(real_lap_batch, dim=0).to(device)
    labels_tensor = torch.stack(labels_batch, dim=0).to(device)
    real_adj = torch.stack(adjacency_batch, dim=0).to(device)
    
    n_labeled = int(n_samples * label_percent / 100)
    labeled_indices = torch.stack([torch.randperm(n_samples)[:n_labeled] for _ in range(batch_size)], dim=0).to(device)
    context_indices = torch.stack([torch.randperm(n_labeled)[:context_size] for _ in range(batch_size)], dim=0).to(device)
    all_indices = torch.arange(n_labeled).expand(batch_size, n_labeled).to(device)
    mask = torch.zeros(batch_size, n_labeled, dtype=torch.bool).to(device)
    for i in range(batch_size):
        mask[i].scatter_(0, context_indices[i], True)
    query_indices = all_indices[~mask].view(batch_size, n_labeled - context_size).to(device)
    
    real_eigs = []
    for b in range(batch_size):
        _, vecs = torch.linalg.eigh(real_lap[b])
        real_eigs.append(vecs[:, :k_feat])
    real_ev = torch.stack(real_eigs, dim=0)
    
    cached_data = {
        'raw_data': raw_data,
        'real_lap': real_lap,
        'labels_tensor': labels_tensor,
        'real_adj': real_adj,
        'labeled_indices': labeled_indices,
        'context_indices': context_indices,
        'query_indices': query_indices,
        'real_ev': real_ev
    }
    
    torch.save(cached_data, file_path)
    print(f"Saved torus data to {file_path}")
    
    return raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev


def generate_in_context_torus_graphs(Z, batch_size, n_samples, k_values, max_edges, noise=0.0, base_seed=0, k_feat=4, label_percent=100, context_size=0, model=None, use_exact_ev=False, device=None):
    """
    Generate in-context learning data for torus dataset.
    
    This function stores:
    - Normalized Laplacian in Z[:, :, :n]
    - Adjacency in Z[:, :, n:2n]
    - Eigenvectors in Z[:, :, 2n:]
    
    Args:
        Z: Zero tensor to populate with data
        batch_size: Number of graphs to generate
        n_samples: Number of nodes per graph
        k_values: K nearest neighbors for graph construction
        max_edges: Maximum edges to consider
        noise: Amount of noise to add
        base_seed: Base random seed
        k_feat: Number of eigenvector features
        label_percent: Percentage of labeled nodes
        context_size: Size of context for in-context learning
        model: Optional model to predict eigenvectors
        use_exact_ev: Whether to use exact eigenvectors
        device: Computation device
        
    Returns:
        embedding, labeled_data, labeled_indices, context_indices, query_indices
    """
    assert label_percent > 0 and label_percent <= 100
    n_labeled = int(n_samples * label_percent / 100)
    assert context_size < n_labeled
    
    if isinstance(k_values, int):
        k_values = [k_values]
    
    if use_exact_ev:
        embedding = torch.zeros([batch_size, n_samples, k_feat], device=device)
    
    for i in range(batch_size):
        seed = base_seed + i
        adj, L_test, eigenvals, eigenvecs = generate_weighted_torus_graph(
            n_samples=n_samples,
            scale=10,
            k=k_values[0] if isinstance(k_values, list) else k_values,
            seed=seed,
            return_extra=False,
            device=device
        )
        lap = L_test.to(device)
        eigenvecs_selected = eigenvecs[:, :k_feat]
        eigenvecs_selected /= (np.linalg.norm(eigenvecs_selected, axis=1, keepdims=True) + 1e-10)
        eigenvecs_selected = torch.from_numpy(eigenvecs_selected).float().to(device)
        Z[i, :, :n_samples] = lap                       
        Z[i, :, n_samples:2*n_samples] = adj.to(device)   
        Z[i, :, 2*n_samples:] = eigenvecs_selected        
        if use_exact_ev:
            actual_embedding = eigenvecs[:, :k_feat]
            embedding[i, :, :] = torch.from_numpy(actual_embedding / (np.linalg.norm(actual_embedding, axis=1, keepdims=True) + 1e-10)).float().to(device)
            
    if not use_exact_ev:
        model.eval()
        with torch.no_grad():
            output = model(Z)
            predicted_ev = output[:, :, -k_feat:].cpu().numpy()
        embedding = predicted_ev / (np.linalg.norm(predicted_ev, axis=1, keepdims=True) + 1e-10)
        embedding = torch.from_numpy(embedding).float().to(device)
    
    # Assign labels based on torus geodesic distance.
    # Generate one sample of torus data to get parameter positions.
    t, data = gen_random_data(batch_size, n_samples, type='torus')
    data = data.to(device)
    labels = torch.zeros(batch_size, n_samples, device=device)
    for b in range(batch_size):
        center_idx = torch.randint(0, n_samples, (1,)).item()
        center_point = data[b, center_idx]
        theta_center = center_point[0]
        phi_center = center_point[1]
        theta_all = data[b, :, 0]
        phi_all = data[b, :, 1]
        dtheta = torch.abs(theta_all - theta_center)
        dtheta = torch.minimum(dtheta, 2*torch.pi - dtheta)
        dphi = torch.abs(phi_all - phi_center)
        dphi = torch.minimum(dphi, 2*torch.pi - dphi)
        geodesic_dist = torch.sqrt(dtheta**2 + dphi**2)
        labels[b] = (geodesic_dist < 0.5).long()
    
    labeled_indices = torch.stack([torch.randperm(n_samples)[:n_labeled] for _ in range(batch_size)]).to(device)
    labeled_data = labels.gather(1, labeled_indices)
    context_indices = torch.stack([torch.randperm(n_labeled)[:context_size] for _ in range(batch_size)]).to(device)
    all_indices = torch.arange(n_labeled).expand(batch_size, n_labeled).to(device)
    mask = torch.zeros(batch_size, n_labeled, dtype=torch.bool).to(device)
    mask.scatter_(1, context_indices, True)
    query_indices = all_indices[~mask].view(batch_size, n_labeled - context_size).to(device)
    
    return embedding, labeled_data, labeled_indices, context_indices, query_indices


def gen_random_data(n_batch, n_samples, type='swissroll'):
    """
    Generate random data of different types, including circles, swiss roll, line,
    sphere, cylinder, and now torus.
    
    Args:
        n_batch (int): Number of batches to generate
        n_samples (int): Number of samples per batch
        type (str): Type of data to generate ('circles', 'swissroll', 'line', 'sphere', 'cylinder', or 'torus')
        
    Returns:
        t (torch.Tensor): Parameter values used to generate the data.
                           For 'swissroll', this is the 1D parameter.
                           For 'sphere', 'cylinder', or 'torus', this returns the angular (or multi–angular) parameter.
        data (torch.Tensor): Generated data points.
    """
    if type=='circles':
        n0 = int(n_samples/5)
        r0 = 0.1
        r1 = 0.6
        t0 = torch.rand(size=(n_batch, 2*n0))
        t1 = torch.rand(size=(n_batch, n0))
        t2 = torch.rand(size=(n_batch, 2*n0))
        t0, _ = torch.sort(t0)
        t1, _ = torch.sort(t1)
        t2, _ = torch.sort(t2)
        t = torch.cat((t0, t1+1, t2+2), dim=1)
        x0 = r0*torch.cos(t0*2*torch.pi)
        y0 = r0*torch.sin(t0*2*torch.pi)
        x1 = torch.zeros_like(t1)
        y1 = r0 + t1 * (r1-r0)
        x2 = r1 * torch.cos(t2*2*torch.pi)
        y2 = r1 * torch.sin(t2*2*torch.pi)
        xs = torch.cat((x0, x1, x2), dim=1)
        ys = torch.cat((y0, y1, y2), dim=1)
        data = torch.cat((xs[:,:,None], ys[:,:,None]), dim=2)
    elif type=='swissroll':
        n0 = int(n_samples)
        t0 = torch.rand(size=(n_batch, n0))
        t0, _ = torch.sort(t0)
        t = t0
        x0 = t0**2*torch.cos(t0*4*torch.pi)
        y0 = t0**2*torch.sin(t0*4*torch.pi)
        data = torch.cat((x0[:,:,None], y0[:,:,None]), dim=2)
    elif type=='line':
        n0 = int(n_samples)
        t0 = torch.rand(size=(n_batch, n0))
        t0, _ = torch.sort(t0)
        t = t0
        x0 = torch.zeros_like(t0)
        y0 = t0
        data = torch.cat((x0[:,:,None], y0[:,:,None]), dim=2)
    elif type=='sphere':
        u = torch.rand(n_batch, n_samples)
        v = torch.rand(n_batch, n_samples)
        theta = torch.acos(2*u - 1)
        phi = 2 * torch.pi * v
        x = torch.sin(theta) * torch.cos(phi)
        y = torch.sin(theta) * torch.sin(phi)
        z = torch.cos(theta)
        t = theta
        data = torch.cat([x.unsqueeze(2), y.unsqueeze(2), z.unsqueeze(2)], dim=2)
    elif type=='cylinder':
        theta = 2 * torch.pi * torch.rand(n_batch, n_samples)
        z = torch.rand(n_batch, n_samples) * 2 - 1
        x = torch.cos(theta)
        y = torch.sin(theta)
        t = theta
        data = torch.cat([x.unsqueeze(2), y.unsqueeze(2), z.unsqueeze(2)], dim=2)
    elif type=='torus':
        # For a flat torus, sample (theta, phi) uniformly in [0, 2pi)².
        theta = 2 * torch.pi * torch.rand(n_batch, n_samples)
        phi = 2 * torch.pi * torch.rand(n_batch, n_samples)
        # For compatibility with our 3D-based pipeline, embed as (theta, phi, 0)
        t = torch.stack([theta, phi], dim=2)  # t has shape [n_batch, n_samples, 2]
        data = torch.cat([theta.unsqueeze(2), phi.unsqueeze(2), torch.zeros(n_batch, n_samples, 1)], dim=2)
    else:
        raise ValueError(f"Unknown data type: {type}")
    return t, data


def torus_distance_matrix(data, period=2*np.pi):
    """
    Compute the pairwise geodesic distance matrix on the flat torus.
    The input data is assumed to be of shape [n, 2] (theta, phi).
    
    Args:
        data (torch.Tensor): Tensor of shape [n, 2].
        period (float): The period in each coordinate (default 2*pi).
        
    Returns:
        torch.Tensor: Pairwise distance matrix of shape [n, n].
    """
    n = data.shape[0]
    theta = data[:, 0].unsqueeze(1)  # [n, 1]
    phi = data[:, 1].unsqueeze(1)    # [n, 1]
    
    dtheta = torch.abs(theta - theta.t())
    dtheta = torch.minimum(dtheta, torch.tensor(period, device=data.device) - dtheta)
    
    dphi = torch.abs(phi - phi.t())
    dphi = torch.minimum(dphi, torch.tensor(period, device=data.device) - dphi)
    
    D = torch.sqrt(dtheta**2 + dphi**2)
    return D


def random_data_to_adjacency_torus(data, scale=4):
    """
    Convert torus data points to an adjacency matrix using an RBF kernel,
    using the geodesic distance on the flat torus.
    
    Args:
        data (torch.Tensor): Data points of shape [B, n_sample, 3], where only the first two coordinates (theta, phi) are used.
        scale (float): Scale parameter for RBF kernel.
        
    Returns:
        torch.Tensor: Adjacency matrix with RBF weights.
    """
    B, n, d = data.shape
    # Use only the first two dimensions (theta, phi)
    adj_matrices = []
    for b in range(B):
        points = data[b, :, :2]  # shape [n, 2]
        D = torus_distance_matrix(points)
        A = torch.exp(-scale * D**2)
        adj_matrices.append(A)
    return torch.stack(adj_matrices, dim=0)


def smallest_k_indices(inv_distance_matrix, k):
    """
    Find the indices of the k largest values in each row of the inverse distance matrix.
    
    Args:
        inv_distance_matrix (torch.Tensor): Inverse distance matrix.
        k (int): Number of nearest neighbors to find.
        
    Returns:
        torch.Tensor: Indices of k-nearest neighbors for each node.
    """
    n = inv_distance_matrix.size(0)
    inv_distance_matrix = inv_distance_matrix.clone()
    inv_distance_matrix.fill_diagonal_(float(-1))
    indices = torch.topk(inv_distance_matrix, k, dim=-1).indices
    return indices


def generate_small_torus_in_3d(n_samples=100, scale_rbf=10, k_nn=6, seed=0, device=None):
    """
    Generate a flat torus (embedded in R^3 as (theta, phi, 0)) with a normalized Laplacian.
    
    This function samples n_samples points uniformly from the parameter space [0, 2pi)²,
    computes the RBF adjacency using the geodesic distance on the torus (accounting for periodicity),
    builds a k–NN graph, and computes the normalized Laplacian.
    
    Labels are assigned based on the torus geodesic distance. A random point is chosen,
    and all points with geodesic distance (computed using the wrapped differences in theta and phi)
    less than a threshold (here 0.5) are labeled as one class.
    
    Args:
        n_samples (int): Number of samples to generate.
        scale_rbf (float): Scale parameter for the RBF kernel.
        k_nn (int): Number of nearest neighbors for graph construction.
        seed (int): Random seed for reproducibility.
        device (torch.device): Device to create tensors on.
        
    Returns:
        L (torch.Tensor): Normalized Laplacian matrix.
        xyzt (numpy.ndarray): 3D coordinates of the points (shape [n_samples, 3]).
        labels (numpy.ndarray): Binary labels for the points.
        adjacency (numpy.ndarray): Adjacency matrix.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    n_batch = 1
    t, data = gen_random_data(n_batch, n_samples, type='torus')
    data = data.to(device)  # shape [1, n_samples, 3]
    
    # Compute RBF adjacency using geodesic distances on the torus.
    A_rbf = random_data_to_adjacency_torus(data, scale=scale_rbf).to(device)  # shape [1, n_samples, n_samples]
    A_rbf = A_rbf[0]  # [n_samples, n_samples]
    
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
    
    # Assign labels based on torus geodesic distance.
    chosen_idx = np.random.randint(0, n_samples)
    chosen_point = data[0, chosen_idx]  # (theta, phi, 0)
    theta_chosen = chosen_point[0]
    phi_chosen = chosen_point[1]
    theta_all = data[0, :, 0]
    phi_all = data[0, :, 1]
    dtheta = torch.abs(theta_all - theta_chosen)
    dtheta = torch.minimum(dtheta, 2*torch.pi - dtheta)
    dphi = torch.abs(phi_all - phi_chosen)
    dphi = torch.minimum(dphi, 2*torch.pi - dphi)
    geodesic_distances = torch.sqrt(dtheta**2 + dphi**2)
    labels = (geodesic_distances < 0.5).long().cpu().numpy()
    xyzt = data[0].cpu().numpy()  # shape [n_samples, 3]
    
    return L, xyzt, labels, adjacency.cpu().numpy()


def generate_weighted_torus_graph(n_samples=100, scale=10, k=6, seed=5, return_extra=False, model=None, use_predicted_laplacian=False, k_feat=4, device=None):
    """
    Generate a torus dataset with a weighted graph and compute its Laplacian.
    Optionally use a model to predict the Laplacian.
    
    This function uses the flat torus (via gen_random_data with type 'torus') and then applies
    random scaling, rotation (in the parameter space), and translation (only in the theta-phi plane)
    to mimic randomness.
    
    Labels are assigned based on the torus geodesic distance.
    
    Args:
        n_samples (int): Number of samples in the torus.
        scale (float): Scale parameter for the RBF kernel.
        k (int): Number of nearest neighbors for graph construction.
        seed (int): Random seed for reproducibility.
        return_extra (bool): Whether to return additional data for visualization.
        model: Optional model to predict the Laplacian.
        use_predicted_laplacian (bool): Whether to use the model to predict Laplacian.
        k_feat (int): Number of eigenvector features to select.
        device: Device to create tensors on.
        
    Returns:
        If return_extra=True: (t, a_translated, adj, L_test, target_eigenvals, target_ev)
        Otherwise: (adj, L_test, target_eigenvals, target_ev)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    t, a = gen_random_data(1, n_samples, type='torus')
    a = a.to(device)  # shape [1, n_samples, 3]
    
    # Apply random scaling in the parameter space.
    scale_factor = np.random.uniform(0.8, 1.2)
    a_translated = a * scale_factor  # only theta and phi are affected; third coordinate remains 0.
    
    # Apply random rotation in the (theta,phi) plane.
    theta_rot = np.random.uniform(0, 2 * np.pi)
    rotation_matrix = torch.tensor([
        [np.cos(theta_rot), -np.sin(theta_rot)],
        [np.sin(theta_rot),  np.cos(theta_rot)]
    ], dtype=torch.float32, device=device)
    a_params = a_translated[0, :, :2]  # extract theta and phi
    a_rotated_params = torch.matmul(a_params, rotation_matrix.t())
    a_translated[0, :, :2] = a_rotated_params
    
    # Apply random translation in the (theta,phi) plane.
    translation = torch.tensor([np.random.uniform(-0.5, 0.5), np.random.uniform(-0.5, 0.5)], dtype=torch.float32, device=device)
    a_translated[0, :, :2] += translation.unsqueeze(0)
    
    # Wrap the parameters back to [0, 2pi)
    a_translated[0, :, 0] = a_translated[0, :, 0] % (2*torch.pi)
    a_translated[0, :, 1] = a_translated[0, :, 1] % (2*torch.pi)
    
    # Compute RBF similarities using the torus distance.
    # Create a custom distance matrix from the first two coordinates.
    inv_distances = random_data_to_adjacency_torus(a_translated, scale=scale)
    knn_indices = smallest_k_indices(inv_distances[0, :, :], k)
    adj = torch.zeros((n_samples, n_samples), dtype=torch.float32, device=device)
    for i in range(knn_indices.shape[0]):
        for j in knn_indices[i, :]:
            if j < n_samples:
                weight = inv_distances[0, i, j].item()
                adj[i, j] = weight
                adj[j, i] = weight

    if use_predicted_laplacian and model is not None:
        Z_input_for_model = torch.zeros(1, n_samples, 2 * n_samples + k_feat, device=device)
        for row_idx in range(n_samples):
            Z_input_for_model[0, row_idx, 0:2] = a_translated[0, row_idx, :2]
        model.eval()
        with torch.no_grad():
            predicted_output = model(Z_input_for_model)
            predicted_laplacian_rows = predicted_output[:, :, n_samples:2*n_samples]
            L_test = predicted_laplacian_rows[0].to(device)
    else:
        degree = torch.sum(adj, dim=1)
        degree[degree == 0] = 1.0
        D_inv_sqrt = torch.diag(degree.pow(-0.5))
        L_test = torch.eye(adj.size(0), device=device) - D_inv_sqrt @ adj @ D_inv_sqrt
    
    target_eigenvals, target_ev_torch = torch.linalg.eigh(L_test)
    target_ev = target_ev_torch.cpu().numpy()
    
    if return_extra:
        data_np = a_translated[0].cpu().numpy()
        # Label assignment using torus geodesic distance.
        chosen_idx = np.random.randint(0, n_samples)
        chosen_point = a_translated[0, chosen_idx]
        theta_chosen = chosen_point[0]
        phi_chosen = chosen_point[1]
        theta_all = a_translated[0, :, 0]
        phi_all = a_translated[0, :, 1]
        dtheta = torch.abs(theta_all - theta_chosen)
        dtheta = torch.minimum(dtheta, 2*torch.pi - dtheta)
        dphi = torch.abs(phi_all - phi_chosen)
        dphi = torch.minimum(dphi, 2*torch.pi - dphi)
        geodesic_distances = torch.sqrt(dtheta**2 + dphi**2)
        labels = np.where(geodesic_distances.cpu().numpy() < 1.0, 1, -1)
        return t, a_translated, adj, L_test, target_eigenvals, target_ev
    else:
        return adj, L_test, target_eigenvals, target_ev


def cache_or_compute_test_data(n_samples, scale_rbf, k_nn, test_seed, cache_dir="./cache", force_recompute=False, device=None):
    """
    Cache test data to disk or retrieve it if it exists.
    
    Args:
        n_samples (int): Number of samples.
        scale_rbf (float): Scale parameter for RBF kernel.
        k_nn (int): Number of nearest neighbors.
        test_seed (int): Random seed for test data.
        cache_dir (str): Directory to store cached data.
        force_recompute (bool): Whether to force recomputation even if cache exists.
        device: Device to create tensors on.
        
    Returns:
        tuple: (L_test, xyz_test, labels_test, adjacency)
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_filename = f"{cache_dir}/torus_n{n_samples}_s{scale_rbf}_k{k_nn}_seed{test_seed}.pt"
    
    if os.path.exists(cache_filename) and not force_recompute:
        print(f"Loading cached test data from {cache_filename}")
        cached_data = torch.load(cache_filename)
        L_test = cached_data["L_test"]
        xyz_test = cached_data["xyz_test"]
        labels_test = cached_data["labels_test"]
        adjacency = cached_data["adjacency"]
        if device is not None:
            L_test = L_test.to(device)
        return L_test, xyz_test, labels_test, adjacency
    else:
        print(f"Generating new test data with seed {test_seed}")
        L_test, xyz_test, labels_test, adjacency = generate_small_torus_in_3d(
            n_samples=n_samples,
            scale_rbf=scale_rbf,
            k_nn=k_nn,
            seed=test_seed,
            device=device
        )
        cached_data = {
            "L_test": L_test.cpu(),
            "xyz_test": xyz_test,
            "labels_test": labels_test,
            "adjacency": adjacency
        }
        torch.save(cached_data, cache_filename)
        print(f"Cached test data to {cache_filename}")
        return L_test, xyz_test, labels_test, adjacency


def visualize_adjacency_matrix(adjacency_matrix, title="Adjacency Matrix"):
    """
    Visualize an adjacency matrix as a heatmap.
    
    Args:
        adjacency_matrix: 2D tensor or array representing the adjacency matrix.
        title (str): Title for the plot.
    """
    plt.figure(figsize=(8, 6))
    plt.imshow(adjacency_matrix, cmap='viridis', interpolation='nearest')
    plt.colorbar(label="Edge Weight")
    plt.title(title)
    plt.xlabel("Node Index")
    plt.ylabel("Node Index")
    plt.grid(False)
    plt.show()


def visualize_3d_points(xyz, labels=None, title="3D Points"):
    """
    Visualize points in 3D space.
    
    Args:
        xyz: Array of shape [n_samples, 3] containing 3D coordinates.
        labels: Optional array of labels for coloring the points.
        title (str): Title for the plot.
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    if labels is not None:
        scatter = ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=labels, cmap='bwr', s=40, alpha=0.8)
        legend = ax.legend(*scatter.legend_elements(), title="Classes")
        ax.add_artist(legend)
    else:
        ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], s=40, alpha=0.8)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(title)
    plt.tight_layout()
    plt.show()
