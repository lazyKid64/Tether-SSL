import torch
import numpy as np
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def get_or_generate_data(epoch, batch_size, n_samples, scale_rbf, k_nn, device, label_percent, context_size, k_feat, data_dir="./cached_data",force=False):
    """
    检查是否有缓存数据，如果没有则生成新数据
    
    Args:
        epoch: 当前训练epoch
        batch_size: 批次大小
        n_samples: 每个样本中的点数
        scale_rbf: RBF核函数的缩放参数
        k_nn: KNN参数
        device: 计算设备
        label_percent: 标签百分比
        context_size: 上下文大小
        k_feat: 特征维度
        data_dir: 数据缓存目录
    
    Returns:
        所有数据张量和索引
    """
    try:
        # 创建缓存目录（如果不存在）
        os.makedirs(data_dir, exist_ok=True)
        
        # 构建文件路径
        file_path = os.path.join(data_dir, f"data_epoch_{epoch}.pt")
        if (not force):
        # 检查文件是否存在
            if os.path.exists(file_path):
                print(f"Loading cached data for epoch {epoch}...")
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
        
        print(f"Generating new data for epoch {epoch}...")
    except:
        file_path = os.path.join(data_dir, f"data_epoch_{epoch}.pt")
        print(f"Re Generating new cone data for epoch {epoch}...")
    # 生成新数据
    raw_data_batch = []
    real_lap_batch = []
    labels_batch = []
    adjacency_batch = []
    
    for b in range(batch_size):
        L_true, xyz, labels_np, adjacency = generate_small_swiss_roll_in_3d(
            n_samples=n_samples,
            scale_rbf=scale_rbf,
            k_nn=k_nn,
            seed=epoch*batch_size+b,  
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
    
    # 构建标记与未标记集合
    n_labeled = int(n_samples * label_percent / 100)
    labeled_indices = torch.stack([torch.randperm(n_samples)[:n_labeled] for _ in range(batch_size)], dim=0).to(device)
    context_indices = torch.stack([torch.randperm(n_labeled)[:context_size] for _ in range(batch_size)], dim=0).to(device)
    all_indices = torch.arange(n_labeled).expand(batch_size, n_labeled).to(device)
    mask = torch.zeros(batch_size, n_labeled, dtype=torch.bool).to(device)
    
    for i in range(batch_size):
        mask[i].scatter_(0, context_indices[i], True)
    # import pdb
    # pdb.set_trace()
    query_indices = all_indices[~mask].view(batch_size, n_labeled - context_size).to(device)
    
    # 计算真实特征向量
    real_eigs = []
    for b in range(batch_size):
        _, vecs = torch.linalg.eigh(real_lap[b])
        real_eigs.append(vecs[:, :k_feat])
    real_ev = torch.stack(real_eigs, dim=0)
    

    # Setup Z for generate_in_context_swiss_roll_graphs
    Z = torch.zeros([batch_size, n_samples, 2*n_samples + k_feat], device=device)
    max_edges = n_samples * 6  # Using k_nn=6
    import pdb
    # pdb.set_trace()
    # Generate in-context data - this is the key part we'll use for ICL training
    embedding_, labels_tensor, labeled_indices, context_indices, query_indices = generate_in_context_swiss_roll_graphs(
        Z=Z,
        batch_size=batch_size,
        n_samples=n_samples,
        k_values=6,
        max_edges=max_edges,
        base_seed=epoch*batch_size,
        k_feat=k_feat,
        label_percent=label_percent,
        context_size=context_size,
        model=None,  # No model needed for initial generation
        use_exact_ev=True  # Use exact eigenvectors
    )
    # pdb.set_trace()
    # Setup Z for generate_in_context_swiss_roll_graphs
    Z = torch.zeros([batch_size, n_samples, 2*n_samples + k_feat], device=device)
    max_edges = n_samples * 6  # Using k_nn=6
    
    # # Compute eigenvectors from real Laplacian for PE loss
    # real_eigs = []
    # for b in range(batch_size):
    #     _, vecs = torch.linalg.eigh(real_lap[b])
    #     eigvecs = vecs[:, :k_feat]
    #     # Normalize the eigenvectors
    #     eigvecs = eigvecs / (torch.linalg.norm(eigvecs, axis=0, keepdims=True) + 1e-10)
    #     real_eigs.append(eigvecs)
    # real_ev = torch.stack(real_eigs, dim=0)

    # 保存所有数据到磁盘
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
    print(f"Saved data to {file_path}")
    
    return raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev



def generate_in_context_swiss_roll_graphs(Z, batch_size, n_samples, k_values, max_edges, noise=0.0, base_seed=0, k_feat=4, label_percent=100, context_size=0, model=None, use_exact_ev=False):
    """
    Now we store:
    - Normalized Laplacian in Z[:, :, :n]
    - Adjacency in Z[:, :, n:2n]
    - Eigenvectors in Z[:, :, 2n:]
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert label_percent > 0 and label_percent <= 100
    n_labeled = int(n_samples * label_percent / 100)
    n_nodes = n_samples
    print(context_size,n_labeled)
    assert context_size < n_labeled
    
    if isinstance(k_values, int):
        k_values = [k_values]

    if use_exact_ev:
        embedding = torch.zeros([batch_size, n_samples, k_feat], device=device)
    
    for i in range(batch_size):
        # Use the iteration number or base_seed + i as the seed
        seed = base_seed + i  # Ensures different seeds for each graph
        
        adj, L_test, eigenvals, eigenvecs = generate_weighted_swiss_roll_graph(
            n_samples=n_samples,
            scale=10,
            k=k_values[0] if isinstance(k_values, list) else k_values,
            seed=seed,  # Use the seed based on iteration number
            return_extra=False
        )

        # Use the normalized Laplacian directly
        lap = L_test.to(device)  # L_test is the normalized Laplacian
        
        # Select and normalize eigenvectors
        eigenvecs_selected = eigenvecs[:, :k_feat]
        eigenvecs_selected /= (np.linalg.norm(eigenvecs_selected, axis=1, keepdims=True) + 1e-10)
        eigenvecs_selected = torch.from_numpy(eigenvecs_selected).float().to(device)

        # Fill Z
        Z[i, :, :n_nodes] = lap                    # [n, n], normalized Laplacian
        Z[i, :, n_nodes:2*n_nodes] = adj.to(device)   # [n, n]
        Z[i, :, 2*n_nodes:] = eigenvecs_selected      # [n, k_feat]        

        if use_exact_ev:
            actual_embedding = eigenvecs[:, :k_feat]  # [n_samples, k_feat]
            embedding[i, :, :] = torch.from_numpy(actual_embedding / (np.linalg.norm(actual_embedding, axis=1, keepdims=True) + 1e-10)).float().to(device)
            
    if not use_exact_ev:
        # Make predictions with PE transformer
        model.eval()
        with torch.no_grad():
            output = model(Z)  # Shape: [batch_size, n_samples, n + (n+k)]
            # Extract predicted eigenvectors
            predicted_ev = output[:, :, -k_feat:].cpu().numpy()  # [batch_size, n_samples, k_feat]
        
        # Predicted embedding
        embedding = predicted_ev / (np.linalg.norm(predicted_ev, axis=1, keepdims=True) + 1e-10)
        embedding = torch.from_numpy(embedding).float().to(device)

    # Assign labels based on t for visualization
    # We have 't' from Cell 6 or we can re-generate t using the same seed and n_samples
    t, data = gen_random_data(batch_size, n_samples, type='swissroll')
    data = data.to(device)
    labels = torch.from_numpy(np.where(t.cpu().numpy() < np.median(t.cpu().numpy()), 1, 0)).to(device)
    
    # Get labeled indices
    labeled_indices = torch.stack([torch.randperm(n_samples)[:n_labeled] for _ in range(batch_size)]).to(device)
    labeled_data = labels
    # labeled_data = labels.gather(-1, labeled_indices)
    
    # Get context indices
    context_indices = torch.stack([torch.randperm(n_labeled)[:context_size] for _ in range(batch_size)]).to(device)
    
    all_indices = torch.arange(n_labeled).expand(batch_size, n_labeled).to(device)  # Shape [B, n_labeled]

    # Create a mask for indices present in the input tensor
    mask = torch.zeros(batch_size, n_labeled, dtype=torch.bool).to(device)
    mask.scatter_(1, context_indices, True)
            
    # Invert the mask to get query indices
    query_indices = all_indices[~mask].view(batch_size, n_labeled - context_size).to(device)  # Shape [B, n_labeled - context_size]
    import pdb

    # pdb.set_trace()
    return embedding , labeled_data, labeled_indices, context_indices, query_indices


def gen_random_data(n_batch, n_samples, type='swissroll'):
    """
    Generate random data of different types, including Swiss roll.
    
    Args:
        n_batch (int): Number of batches to generate
        n_samples (int): Number of samples per batch
        type (str): Type of data to generate ('circles', 'swissroll', or 'line')
        
    Returns:
        t (torch.Tensor): Parameter values used to generate the data
        data (torch.Tensor): Generated data points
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
    
    else:
        raise ValueError(f"Unknown data type: {type}")

    return t, data


def random_data_to_adjacency(data, scale=4):
    """
    Convert data points to an adjacency matrix using RBF kernel.
    
    Args:
        data (torch.Tensor): Data points of shape [B, n_sample, dim]
        scale (float): Scale parameter for RBF kernel
        
    Returns:
        torch.Tensor: Adjacency matrix with RBF weights
    """
    B, n, d = data.shape
    # distance(vi, vj) = ||vi - vj||^2 = ||vi||^2 + ||vj||^2 - 2<vi,vj>
    norms = torch.norm(data, p=2, dim=2)**2
    euclidean_distances = norms[:,:,None] + norms[:,None,:] - 2 * torch.einsum('Bni,Bmi->Bnm', (data, data))
    inv_rbf_distances = torch.exp(-scale * euclidean_distances)
    
    return inv_rbf_distances


def smallest_k_indices(inv_distance_matrix, k):
    """
    Find the indices of the k largest values in each row of the inverse distance matrix.
    This corresponds to the k nearest neighbors in the original space.
    
    Args:
        inv_distance_matrix (torch.Tensor): Inverse distance matrix
        k (int): Number of nearest neighbors to find
        
    Returns:
        torch.Tensor: Indices of k-nearest neighbors for each node
    """
    # Mask the diagonal to exclude self-loops
    n = inv_distance_matrix.size(0)
    inv_distance_matrix = inv_distance_matrix.clone()  # Avoid modifying the original
    inv_distance_matrix.fill_diagonal_(float(-1))  # Set diagonal to a negative value
    
    # Find the indices of the k largest values in each row
    indices = torch.topk(inv_distance_matrix, k, dim=-1).indices
    
    return indices


def generate_small_swiss_roll_in_3d(n_samples=100, scale_rbf=10, k_nn=6, seed=0, device=None):
    """
    Generate a 3D Swiss roll with a normalized Laplacian.
    
    Args:
        n_samples (int): Number of samples to generate
        scale_rbf (float): Scale parameter for RBF kernel
        k_nn (int): Number of nearest neighbors for graph construction
        seed (int): Random seed for reproducibility
        device (torch.device): Device to create tensors on
        
    Returns:
        L (torch.Tensor): Normalized Laplacian matrix
        xyz (numpy.ndarray): 3D coordinates of the points
        labels (numpy.ndarray): Binary labels for the points
        adjacency (torch.Tensor): Optional adjacency matrix
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    # Set random seeds for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Generate 2D Swiss roll and embed in 3D
    n_batch = 1

    # random_values = 0.8 + 0.4 * torch.rand(size=(n_batch, n_samples))
    # sqrt_values = torch.sqrt(random_values)
    
    # t0 = sqrt_values

    # print(sqrt_values)
    t0 = torch.rand(size=(n_batch, n_samples))
    t0, _ = torch.sort(t0, dim=1)
    x0 = (t0**2)*torch.cos(t0*4*torch.pi)
    y0 = (t0**2)*torch.sin(t0*4*torch.pi)
    data2d = torch.cat([x0[:,:,None], y0[:,:,None]], dim=2)  # [1, n_samples, 2]

    # Scale to diameter ~0.1
    # data2d = data2d * 0.1

    # Add z=1 dimension
    z_col = torch.ones((1, n_samples, 1), dtype=data2d.dtype)
    data3d = torch.cat([data2d, z_col], dim=2).to(device)  # [1, n_samples, 3]

    # Compute RBF adjacency
    dist_sq = torch.cdist(data3d[0], data3d[0], p=2)**2
    A_rbf = torch.exp(-scale_rbf*dist_sq).to(device)

    # Build k-NN graph
    idx_topk = smallest_k_indices(A_rbf, k_nn)  # shape [n_samples, k_nn]
    adjacency = torch.zeros((n_samples, n_samples), device=device)
    for i in range(n_samples):
        for j in idx_topk[i]:
            adjacency[i, j] = A_rbf[i, j]
            adjacency[j, i] = A_rbf[j, i]  # Ensure symmetry

    # Compute normalized Laplacian: L = I - D^(-1/2) A D^(-1/2)
    deg = adjacency.sum(dim=1)
    deg[deg < 1e-10] = 1e-10  # Avoid division by zero
    D_inv_sqrt = torch.diag(deg.pow(-0.5))
    L = torch.eye(n_samples, device=device) - D_inv_sqrt @ adjacency @ D_inv_sqrt

    # Create labels based on t0 parameter
    labels = (t0[0] < torch.median(t0[0])).long().cpu().numpy()
    xyz = data3d[0].cpu().numpy()  # shape [n_samples, 3]

    # return L, xyz, labels
    return L, xyz, labels,adjacency.cpu().numpy()


def generate_weighted_swiss_roll_graph(n_samples=100, scale=10, k=6, seed=5, return_extra=False, model=None, use_predicted_laplacian=False, k_feat=4, device=None):
    """
    Generate a Swiss roll dataset with a weighted graph and compute its Laplacian.
    Optionally use a model to predict the Laplacian instead of computing it directly.
    
    Args:
        n_samples (int): Number of samples in the Swiss roll
        scale (float): Scale parameter for the RBF kernel
        k (int): Number of nearest neighbors for graph construction
        seed (int): Random seed for reproducibility
        return_extra (bool): Whether to return additional data for visualization
        model: Optional model to predict the Laplacian
        use_predicted_laplacian (bool): Whether to use the model to predict Laplacian
        k_feat (int): Number of eigenvector features to select
        device: Device to create tensors on
        
    Returns:
        Multiple tensors depending on return_extra:
        - Always: adjacency, normalized Laplacian, eigenvalues, eigenvectors
        - If return_extra=True: Also t, a_translated (raw data)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    # Set seeds for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Generate Swiss roll data
    t, a = gen_random_data(1, n_samples, type='swissroll')

    # Embed in 3D space with z=1
    z_coords = torch.ones((1, n_samples, 1))
    a_translated = torch.cat([a, z_coords], dim=2)

    # Apply random scaling (only on x and y)
    scale_factor = np.random.uniform(0.02, 0.1)
    a_translated[:, :, :2] = a_translated[:, :, :2] * scale_factor

    # Apply random rotation (only on x and y)
    theta = np.random.uniform(0, 2 * np.pi)
    rotation_matrix = torch.tensor([
        [np.cos(theta), -np.sin(theta), 0],
        [np.sin(theta), np.cos(theta), 0],
        [0, 0, 1]
    ], dtype=torch.float32)
    a_rotated = torch.matmul(a_translated, rotation_matrix)

    # Apply random translation (only on x and y)
    translation_x = np.random.uniform(-1, 1)
    translation_y = np.random.uniform(-1, 1)
    translation = torch.tensor([[[translation_x, translation_y, 0]]], dtype=torch.float32)
    a_translated = a_rotated + translation

    # Compute RBF similarities
    inv_distances = random_data_to_adjacency(a_translated[:, :, :2], scale=scale)

    # Construct k-NN adjacency matrix
    knn_indices = smallest_k_indices(inv_distances[0, :, :], k)
    adj = torch.zeros((n_samples, n_samples), dtype=torch.float32)
    for i in range(knn_indices.shape[0]):
        for j in knn_indices[i, :]:
            if j < n_samples:
                weight = inv_distances[0, i, j].item()
                adj[i, j] = weight
                adj[j, i] = weight  # Ensure symmetry

    # Either compute or predict the Laplacian
    if use_predicted_laplacian and model is not None:
        # Prepare input for the model
        Z_input_for_model = torch.zeros(1, n_samples, 2 * n_samples + k_feat, device=device)
        for row_idx in range(n_samples):
            Z_input_for_model[0, row_idx, 0:3] = a_translated[0, row_idx, :]  # Store (x, y, z)

        # Predict Laplacian rows using the model
        model.eval()
        with torch.no_grad():
            predicted_output = model(Z_input_for_model)
            predicted_laplacian_rows = predicted_output[:, :, n_samples:2*n_samples]  # [1, n, n]
            L_test = predicted_laplacian_rows[0].to(device)  # [n, n]
    else:
        # Compute normalized Laplacian directly
        degree = torch.sum(adj, dim=1)
        degree[degree == 0] = 1.0  # Avoid division by zero
        D_inv_sqrt = torch.diag(degree.pow(-0.5))
        L_test = torch.eye(adj.size(0)) - D_inv_sqrt @ adj @ D_inv_sqrt

    # Compute eigenvalues and eigenvectors
    target_eigenvals, target_ev_torch = torch.linalg.eigh(L_test)
    target_ev = target_ev_torch.cpu().numpy()

    if return_extra:
        # Additional plotting and visualization data
        data = a_translated[0].cpu().numpy()
        
        # Assign labels based on median of t
        labels = np.where(t[0].cpu().numpy() < np.median(t[0].cpu().numpy()), 1, -1)
        
        return t, a_translated, adj, L_test, target_eigenvals, target_ev
    else:
        return adj, L_test, target_eigenvals, target_ev


def cache_or_compute_test_data(n_samples, scale_rbf, k_nn, test_seed, cache_dir="./cache", force_recompute=False, device=None):
    """
    Cache test data to disk or retrieve it if it exists.
    
    Args:
        n_samples (int): Number of samples
        scale_rbf (float): Scale parameter for RBF kernel
        k_nn (int): Number of nearest neighbors
        test_seed (int): Random seed for test data
        cache_dir (str): Directory to store cached data
        force_recompute (bool): Whether to force recomputation even if cache exists
        device: Device to create tensors on
        
    Returns:
        tuple: (L_test, xyz_test, labels_test, adjacency)
    """
    # Create cache directory if it doesn't exist
    os.makedirs(cache_dir, exist_ok=True)
    
    # Create a unique filename based on parameters
    cache_filename = f"{cache_dir}/swiss_roll_n{n_samples}_s{scale_rbf}_k{k_nn}_seed{test_seed}.pt"
    
    if os.path.exists(cache_filename) and not force_recompute:
        # Load cached data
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
        # Generate new data
        print(f"Generating new test data with seed {test_seed}")
        L_test, xyz_test, labels_test, adjacency = generate_small_swiss_roll_in_3d(
            n_samples=n_samples,
            scale_rbf=scale_rbf,
            k_nn=k_nn,
            seed=test_seed,
            device=device
        )
        
        # Cache the data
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
        adjacency_matrix: 2D tensor or array representing the adjacency matrix
        title (str): Title for the plot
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
        xyz: Array of shape [n_samples, 3] containing 3D coordinates
        labels: Optional array of labels for coloring the points
        title (str): Title for the plot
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