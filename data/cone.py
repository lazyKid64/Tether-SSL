import torch
import numpy as np
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
def get_or_generate_data_cone(epoch, batch_size, n_samples, scale_rbf, k_nn, device, label_percent, context_size, k_feat, data_dir="./cached_data", force=False, args=None):
    """
    Check for cached cone data, or generate new data if it doesn't exist.
    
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
        args: Command line arguments object
    
    Returns:
        Tuple of all data tensors and indices:
        (raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev)
    """
    os.makedirs(data_dir, exist_ok=True)
    
    # Add appropriate suffix to the cache filename based on which parameters are provided
    angle_suffix = ""
    if args is not None:
        if hasattr(args, 'fixed_cone_angle') and args.fixed_cone_angle is not None:
            angle_suffix = f"_fixedAngle_{args.fixed_cone_angle:.4f}"
        elif (hasattr(args, 'min_cone_angle') and args.min_cone_angle is not None and 
              hasattr(args, 'max_cone_angle') and args.max_cone_angle is not None):
            angle_suffix = f"_angleRange_{args.min_cone_angle:.4f}_{args.max_cone_angle:.4f}"
    
    file_path = os.path.join(data_dir, f"cone_data_epoch_{epoch}{angle_suffix}.pt")
    try:
        if (not force) and os.path.exists(file_path):
            print(f"Loading cached cone data for epoch {epoch}...")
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
        
        print(f"Generating new cone data for epoch {epoch}{angle_suffix}...")
    except:
        print(f"Re-generating new cone data for epoch {epoch}{angle_suffix}...")
    
    raw_data_batch = []
    real_lap_batch = []
    labels_batch = []
    adjacency_batch = []
    
    for b in range(batch_size):
        L_true, xyz, labels_np, adjacency = generate_small_cone_in_3d(
            n_samples=n_samples,
            scale_rbf=scale_rbf,
            k_nn=k_nn,
            seed=epoch*batch_size+b,  
            device=device,
            args=args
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
    print(f"Saved cone data to {file_path}")
    
    return raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev

def generate_in_context_cone_graphs(Z, batch_size, n_samples, k_values, max_edges, noise=0.0, base_seed=0, k_feat=4, label_percent=100, context_size=0, model=None, use_exact_ev=False, device=None):
    """
    Generate in-context learning data for cone dataset. Similar to the Swiss roll version but using cone data.
    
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
        adj, L_test, eigenvals, eigenvecs = generate_weighted_cone_graph(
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
    
    # Assign labels based on geodesic distance for cone dataset.
    # Generate one sample of cone data to get point positions.
    t, data = gen_random_data(batch_size, n_samples, type='cone')
    data = data.to(device)
    labels = torch.zeros(batch_size, n_samples, device=device)
    for b in range(batch_size):
        # Choose a random point as center
        center_idx = torch.randint(0, n_samples, (1,)).item()
        center_point = data[b, center_idx]  # (s, theta, 0)
        s_center = center_point[0]
        theta_center = center_point[1]
        s_all = data[b, :, 0]
        theta_all = data[b, :, 1]
        # Compute wrapped angular difference
        dtheta = torch.abs(theta_all - theta_center)
        dtheta = torch.minimum(dtheta, 2*torch.pi - dtheta)
        # Geodesic distance on the cone:
        # d = sqrt(s1^2 + s2^2 - 2*s1*s2*cos(sin(alpha)*dtheta))
        # Here alpha is stored per sample.
        alpha = data[b, 0, 2]  # use the third coordinate (which stores the cone's apex angle) from the first point as a proxy
        geo_dist = torch.sqrt(s_all**2 + s_center**2 - 2*s_all*s_center*torch.cos(torch.sin(alpha)*dtheta))
        labels[b] = (geo_dist < 0.5).long()
    
    labeled_indices = torch.stack([torch.randperm(n_samples)[:n_labeled] for _ in range(batch_size)]).to(device)
    labeled_data = labels.gather(1, labeled_indices)
    context_indices = torch.stack([torch.randperm(n_labeled)[:context_size] for _ in range(batch_size)]).to(device)
    all_indices = torch.arange(n_labeled).expand(batch_size, n_labeled).to(device)
    mask = torch.zeros(batch_size, n_labeled, dtype=torch.bool).to(device)
    mask.scatter_(1, context_indices, True)
    query_indices = all_indices[~mask].view(batch_size, n_labeled - context_size).to(device)
    
    return embedding, labeled_data, labeled_indices, context_indices, query_indices


# Modify the gen_random_data function to support fixed cone angles
def gen_random_data(n_batch, n_samples, type='swissroll', args=None):
    """
    Generate random data of different types, including circles, swiss roll, line,
    sphere, cylinder, and cone.
    
    Args:
        n_batch (int): Number of batches to generate
        n_samples (int): Number of samples per batch
        type (str): Type of data to generate ('circles', 'swissroll', 'line', 'sphere', 'cylinder', or 'cone')
        args: Command line arguments object containing cone and cylinder parameters
        
    Returns:
        t (torch.Tensor): Parameter values used to generate the data.
        data (torch.Tensor): Generated data points.
    """
    if type=='circles':
        # Code for 'circles' unchanged
        pass
    elif type=='swissroll':
        # Code for 'swissroll' unchanged
        pass
    elif type=='line':
        # Code for 'line' unchanged
        pass
    elif type=='sphere':
        # Sample uniformly on the unit sphere using spherical coordinates.
        # u, v ~ Uniform(0,1)
        u = torch.rand(n_batch, n_samples)
        v = torch.rand(n_batch, n_samples)
        # theta in [0, pi] via inverse transform of cos(theta)
        theta = torch.acos(2*u - 1)
        # phi in [0, 2pi]
        phi = 2 * torch.pi * v
        
        x = torch.sin(theta) * torch.cos(phi)
        y = torch.sin(theta) * torch.sin(phi)
        z = torch.cos(theta)
        
        # t will be theta (analogous to the 1D parameter for the swiss roll)
        t = theta
        
        data = torch.cat([x.unsqueeze(2), y.unsqueeze(2), z.unsqueeze(2)], dim=2)
        
    elif type=='cylinder':
        # Sample uniformly on the lateral surface of a cylinder with variable radius
        # Set default radius range if not provided
        min_radius = 0.5  # Default minimum radius
        max_radius = 2.0  # Default maximum radius
        
        # If args is provided, override defaults
        if args is not None:
            if hasattr(args, 'min_cylinder_radius') and args.min_cylinder_radius is not None:
                min_radius = args.min_cylinder_radius
            if hasattr(args, 'max_cylinder_radius') and args.max_cylinder_radius is not None:
                max_radius = args.max_cylinder_radius
            
        # Generate a random radius for each batch within the specified range
        radius = torch.rand(n_batch, 1) * (max_radius - min_radius) + min_radius
        
        # Theta in [0, 2pi] and z uniformly in [-1, 1]
        theta = 2 * torch.pi * torch.rand(n_batch, n_samples)
        z = torch.rand(n_batch, n_samples) * 2 - 1  # z in [-1, 1]
        
        # Apply the radius to generate the x,y coordinates
        radius_expanded = radius.expand(n_batch, n_samples)
        x = radius_expanded * torch.cos(theta)
        y = radius_expanded * torch.sin(theta)
        
        # Use theta as the 1D parameter
        t = theta
        
        # Store the radius in a fourth coordinate for later reference
        data = torch.cat([
            x.unsqueeze(2), 
            y.unsqueeze(2), 
            z.unsqueeze(2), 
            radius_expanded.unsqueeze(2)  # Store the radius
        ], dim=2)
        
    elif type=='cone':
        # For a cone, sample s in (0,1] and theta in [0,2pi).
        s = torch.rand(n_batch, n_samples) * 0.9 + 0.1  # s in [0.1,1]
        theta = 2 * torch.pi * torch.rand(n_batch, n_samples)
        
        # Default values
        fixed_angle = None
        min_angle = 0.1  # Default minimum angle (about 5.7 degrees)
        max_angle = np.pi/2 - 0.1  # Default maximum angle (about 84.3 degrees)
        
        # If args is provided, override defaults with priority: fixed_cone_angle > (min_cone_angle, max_cone_angle)
        if args is not None:
            if hasattr(args, 'fixed_cone_angle') and args.fixed_cone_angle is not None:
                fixed_angle = args.fixed_cone_angle
            else:
                if hasattr(args, 'min_cone_angle') and args.min_cone_angle is not None:
                    min_angle = args.min_cone_angle
                if hasattr(args, 'max_cone_angle') and args.max_cone_angle is not None:
                    max_angle = args.max_cone_angle
        
        # Generate angle based on parameters
        if fixed_angle is not None:
            # Use the fixed angle for all batches
            alpha = torch.ones(n_batch, 1) * fixed_angle
        else:
            # Generate a random angle within the range for each batch
            alpha = torch.rand(n_batch, 1) * (max_angle - min_angle) + min_angle
            
        # The alpha coordinate will store alpha for all points in that batch
        alpha_full = alpha.expand(n_batch, n_samples)
        t = torch.stack([s, theta], dim=2)  # shape [n_batch, n_samples, 2]
        
        # Now compute 3D embedding: (s*sin(alpha)*cos(theta), s*sin(alpha)*sin(theta), s*cos(alpha))
        x = s * torch.sin(alpha_full) * torch.cos(theta)
        y = s * torch.sin(alpha_full) * torch.sin(theta)
        z = s * torch.cos(alpha_full)
        
        # We also append alpha as a third coordinate for later use in geodesic computation
        data = torch.cat([x.unsqueeze(2), y.unsqueeze(2), z.unsqueeze(2), alpha_full.unsqueeze(2)], dim=2)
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
    norms = torch.norm(data, p=2, dim=2)**2
    euclidean_distances = norms[:,:,None] + norms[:,None,:] - 2 * torch.einsum('Bni,Bmi->Bnm', (data, data))
    inv_rbf_distances = torch.exp(-scale * euclidean_distances)
    return inv_rbf_distances


def smallest_k_indices(inv_distance_matrix, k):
    """
    Find the indices of the k largest values in each row of the inverse distance matrix.
    
    Args:
        inv_distance_matrix (torch.Tensor): Inverse distance matrix
        k (int): Number of nearest neighbors to find
        
    Returns:
        torch.Tensor: Indices of k-nearest neighbors for each node
    """
    n = inv_distance_matrix.size(0)
    inv_distance_matrix = inv_distance_matrix.clone()
    inv_distance_matrix.fill_diagonal_(float(-1))
    indices = torch.topk(inv_distance_matrix, k, dim=-1).indices
    return indices

def generate_small_cone_in_3d(n_samples=100, scale_rbf=10, k_nn=6, seed=0, device=None, args=None):
    """
    Generate a 3D right circular cone (excluding the apex) with a normalized Laplacian.
    
    Args:
        n_samples (int): Number of samples to generate.
        scale_rbf (float): Scale parameter for RBF kernel.
        k_nn (int): Number of nearest neighbors for graph construction.
        seed (int): Random seed for reproducibility.
        device (torch.device): Device to create tensors on.
        args: Command line arguments object
        
    Returns:
        L (torch.Tensor): Normalized Laplacian matrix.
        xyz (numpy.ndarray): 3D coordinates of the points (excluding the stored alpha).
        labels (numpy.ndarray): Binary labels for the points (0 or 1).
        adjacency (numpy.ndarray): Adjacency matrix.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    n_batch = 1
    t, data = gen_random_data(n_batch, n_samples, type='cone', args=args)
    data = data.to(device)  # shape [1, n_samples, 4] (x,y,z,alpha)
    
    # Compute RBF adjacency using Euclidean distances (in 3D, ignoring the stored alpha)
    data_xyz = data[:, :, :3]
    dist_sq = torch.cdist(data_xyz[0], data_xyz[0], p=2)**2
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
    
    # Label assignment: choose a random center and label points with geodesic distance < 0.5 as class 1.
    chosen_idx = np.random.randint(0, n_samples)
    chosen_point = data[0, chosen_idx]  # (x,y,z,alpha)
    # Recover parameters for chosen point:
    # s = distance from origin, theta = angular coordinate.
    s_chosen = torch.norm(chosen_point[:2]) / torch.sin(chosen_point[3])
    # To recover theta, use arctan2 from (x,y)
    theta_chosen = torch.atan2(chosen_point[1], chosen_point[0])
    
    # For all points, recover s and theta
    s_all = torch.norm(data[0, :, :2], dim=1) / torch.sin(data[0, :, 3])
    theta_all = torch.atan2(data[0, :, 1], data[0, :, 0])
    
    dtheta = torch.abs(theta_all - theta_chosen)
    dtheta = torch.minimum(dtheta, 2*torch.pi - dtheta)
    # Use the alpha of the chosen point (or average alpha) for geodesic computation.
    alpha = chosen_point[3]
    geo_distances = torch.sqrt(s_all**2 + s_chosen**2 - 2*s_all*s_chosen*torch.cos(torch.sin(alpha)*dtheta))
    
    labels = (geo_distances < 0.5).long().cpu().numpy()
    if args is not None:
        if hasattr(args, 'geo_distances_thresshold') and args.geo_distances_thresshold is not None:   
            labels = (geo_distances < args.geo_distances_thresshold).long().cpu().numpy()
            # import pdb
            # pdb.set_trace()
    xyz = data[0, :, :3].cpu().numpy()
    # import pdb
    # pdb.set_trace()

    if hasattr(args, 'cone_return_all') and args.cone_return_all is True:
         xyz = data[0, :, :4].cpu().numpy()
    return L, xyz, labels, adjacency.cpu().numpy()


def generate_weighted_cone_graph(n_samples=100, scale=10, k=6, seed=5, return_extra=False, model=None, use_predicted_laplacian=False, k_feat=4, device=None):
    """
    Generate a cone dataset with a weighted graph and compute its Laplacian.
    Optionally use a model to predict the Laplacian.
    
    This function uses the cone manifold (via gen_random_data with type 'cone') and then applies
    random transformations (scaling, rotation, translation) in the parameter space.
    
    Labels are assigned based on the geodesic distance on the cone.
    
    Args:
        n_samples (int): Number of samples in the cone.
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
    
    t, a = gen_random_data(1, n_samples, type='cone')
    a = a.to(device)  # shape [1, n_samples, 4]
    
    # Apply random scaling in parameter space (affecting s and theta)
    scale_factor = np.random.uniform(0.8, 1.2)
    a_translated = a.clone()
    # s and theta are stored in first two coordinates; leave alpha unchanged.
    a_translated[0, :, :2] = a_translated[0, :, :2] * scale_factor
    
    # Apply random rotation (in theta)
    theta_rot = np.random.uniform(0, 2 * np.pi)
    a_params = a_translated[0, :, 1].clone()  # theta values
    a_params = (a_params + theta_rot) % (2*torch.pi)
    a_translated[0, :, 1] = a_params
    
    # Apply random translation in the theta direction
    theta_trans = np.random.uniform(-0.5, 0.5)
    a_translated[0, :, 1] = (a_translated[0, :, 1] + theta_trans) % (2*torch.pi)
    
    # Compute RBF similarities using 3D coordinates (ignoring alpha)
    data_xyz = a_translated[0, :, :3]
    inv_distances = torch.exp(-scale * torch.cdist(data_xyz, data_xyz, p=2)**2)
    
    knn_indices = smallest_k_indices(inv_distances, k)
    adj = torch.zeros((n_samples, n_samples), dtype=torch.float32, device=device)
    for i in range(knn_indices.shape[0]):
        for j in knn_indices[i, :]:
            if j < n_samples:
                weight = inv_distances[i, j].item()
                adj[i, j] = weight
                adj[j, i] = weight
    
    if use_predicted_laplacian and model is not None:
        Z_input_for_model = torch.zeros(1, n_samples, 2 * n_samples + k_feat, device=device)
        for row_idx in range(n_samples):
            Z_input_for_model[0, row_idx, 0:3] = a_translated[0, row_idx, :3]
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
        # Label assignment based on cone geodesic distance.
        chosen_idx = np.random.randint(0, n_samples)
        chosen_point = a_translated[0, chosen_idx]
        s_chosen = torch.norm(chosen_point[:2]) / torch.sin(chosen_point[3])
        theta_chosen = torch.atan2(chosen_point[1], chosen_point[0])
        s_all = torch.norm(a_translated[0, :, :2], dim=1) / torch.sin(a_translated[0, :, 3])
        theta_all = torch.atan2(a_translated[0, :, 1], a_translated[0, :, 0])
        dtheta = torch.abs(theta_all - theta_chosen)
        dtheta = torch.minimum(dtheta, 2*torch.pi - dtheta)
        alpha = chosen_point[3]
        geo_distances = torch.sqrt(s_all**2 + s_chosen**2 - 2*s_all*s_chosen*torch.cos(torch.sin(alpha)*dtheta))
        labels = np.where(geo_distances.cpu().numpy() < 1.0, 1, -1)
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
    os.makedirs(cache_dir, exist_ok=True)
    cache_filename = f"{cache_dir}/cone_n{n_samples}_s{scale_rbf}_k{k_nn}_seed{test_seed}.pt"
    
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
        L_test, xyz_test, labels_test, adjacency = generate_small_cone_in_3d(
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
