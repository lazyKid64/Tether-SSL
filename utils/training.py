import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import json
from datetime import datetime

def L_ev_loss(model, Z, inds=None, k=-1, visualize=False, t=None):
    """
    Loss function for eigenvector prediction with optional visualization.
    
    Args:
        model: The model to evaluate
        Z: Input tensor with Laplacian and other data
        inds: Indices of eigenvectors to use
        k: Number of eigenvectors to consider
        visualize: Whether to visualize normalization process
        t: Current training iteration (for plot title)
        
    Returns:
        loss: Computed loss value
    """
    n = Z.shape[1]
    d = Z.shape[2] - n - n
    assert inds is not None

    # Get Laplacian and compute eigendecomposition
    lap = Z[:, :, :n]
    eigenvals, target = torch.linalg.eigh(lap)
    target = target.real
    
    output = model(Z)
    predicted_ev = output[:, :, -k:]
    
    if inds is not None:
        predicted_ev = predicted_ev[:, :, inds]
        target = target[:, :, inds]

    # Store unnormalized versions
    predicted_unnorm = predicted_ev.clone()
    target_unnorm = target.clone()

    # Normalize
    predicted_ev = predicted_ev / predicted_ev.norm(p=2, dim=1)[:, None, :]
    target = target / target.norm(p=2, dim=1)[:, None, :]

    if visualize:
        plt.figure(figsize=(15, 3*len(inds)))
        for idx, ev_idx in enumerate(inds):
            # Plot predicted eigenvector
            plt.subplot(len(inds), 2, 2*idx + 1)
            plt.plot(predicted_unnorm[0, :, idx].cpu().detach(), 'b-', label='Before')
            plt.plot(predicted_ev[0, :, idx].cpu().detach(), 'r-', label='After')
            plt.title(f'Predicted EV{ev_idx+1} Normalization\nIter {t if t is not None else ""}')
            plt.grid(True)
            plt.legend()

            # Print statistics
            print(f"\nPredicted EV{ev_idx+1} statistics:")
            print("Before normalization:")
            print(f"  Range: [{predicted_unnorm[0,:,idx].min():.3f}, {predicted_unnorm[0,:,idx].max():.3f}]")
            print(f"  Mean: {predicted_unnorm[0,:,idx].mean():.3f}")
            print(f"  Norm: {predicted_unnorm[0,:,idx].norm():.3f}")
            print("After normalization:")
            print(f"  Range: [{predicted_ev[0,:,idx].min():.3f}, {predicted_ev[0,:,idx].max():.3f}]")
            print(f"  Mean: {predicted_ev[0,:,idx].mean():.3f}")
            print(f"  Norm: {predicted_ev[0,:,idx].norm():.3f}")

            # Plot target eigenvector
            plt.subplot(len(inds), 2, 2*idx + 2)
            plt.plot(target_unnorm[0, :, idx].cpu().detach(), 'b-', label='Before')
            plt.plot(target[0, :, idx].cpu().detach(), 'r-', label='After')
            plt.title(f'Target EV{ev_idx+1} Normalization')
            plt.grid(True)
            plt.legend()

        plt.tight_layout()
        plt.show()

    # Compute loss - account for sign ambiguity in eigenvectors
    loss_pos = ((predicted_ev - target).norm(p=2, dim=[1]) ** 2)
    loss_neg = ((-predicted_ev - target).norm(p=2, dim=[1]) ** 2)
    loss = torch.minimum(loss_pos, loss_neg).sum(dim=1).mean()
    
    return loss


def train_logistic_regression(X_train, y_train, X_test, y_test, epochs=50, lr=0.1,device=None):
    """
    Train a logistic regression model.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        epochs: Number of training epochs
        lr: Learning rate
        
    Returns:
        accuracy: Accuracy on test set
    """
    model = torch.nn.Linear(X_train.shape[1], 1)
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(X_train)
        # import pdb
        
        # pdb.set_trace()
        loss = criterion(logits.squeeze(), y_train)
        # print('loss',loss)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        logits_test = model(X_test)
        probs = torch.sigmoid(logits_test.squeeze())
        preds = (probs > 0.5).float()
        acc = (preds == y_test).float().mean().item()
    return acc


def rbf_kernel(X, Y, gamma=1.0):
    """
    Compute RBF kernel between two sets of features.
    
    Args:
        X: First set of features
        Y: Second set of features
        gamma: Kernel bandwidth parameter
        
    Returns:
        K: Kernel matrix
    """
    diff = X.unsqueeze(1) - Y.unsqueeze(0)
    sqdist = (diff**2).sum(dim=2)
    return torch.exp(-gamma * sqdist)
    
import torch.nn as nn
# def train_rkhs_classifier(X_train, y_train, X_test, y_test, gamma=1.0, max_points=20, epochs=500, lr=0.1, device=None):
#     N = X_train.shape[0]
    
#     # Apply subsampling if training set is larger than max_points
#     if N > max_points:
#         # Random sampling without replacement
#         indices = torch.randperm(N)[:max_points]
#         X_train_sub = X_train[indices]
#         y_train_sub = y_train[indices]
#         N = max_points
#     else:
#         X_train_sub = X_train
#         y_train_sub = y_train
    
#     # Move data to device
#     X_train_sub = X_train_sub.to(device)
#     y_train_sub = y_train_sub.to(device)
#     X_test = X_test.to(device)
#     y_test = y_test.to(device)
    
#     # Initialize parameters
#     gamma_param = nn.Parameter(torch.tensor(gamma, device=device), requires_grad=False)
#     alpha = nn.Parameter(torch.zeros(N, 1, device=device))
    
#     # Setup optimizer and loss
#     criterion = torch.nn.BCEWithLogitsLoss()
#     optimizer = torch.optim.SGD([gamma_param, alpha], lr=lr)
    
#     # Training loop
#     for _ in range(epochs):
#         optimizer.zero_grad()
#         K_train = rbf_kernel(X_train_sub, X_train_sub, gamma=gamma_param)
#         logits = K_train @ alpha
#         loss = criterion(logits.squeeze(), y_train_sub)
#         loss.backward()
#         optimizer.step()
#         gamma_param.data.clamp_(min=1e-4)
    
#     # Evaluation
#     with torch.no_grad():
#         K_test = rbf_kernel(X_test, X_train_sub, gamma=gamma_param)
#         logits_test = K_test @ alpha
#         probs = torch.sigmoid(logits_test.squeeze())
        
#         # Original predictions
#         preds_orig = (probs > 0.5).float()
#         acc_orig = (preds_orig == y_test).float().mean().item()
        
#         # Flipped predictions
#         preds_flipped = (probs <= 0.5).float()
#         acc_flipped = (preds_flipped == y_test).float().mean().item()
        
#         # Decide which is better
#         best_acc = max(acc_orig, acc_flipped)
    
#     return best_acc

def rbf_kernel_weighted(X1, X2, gamma=1.0, max_weight=10.0):
    """Modified RBF kernel with diminishing returns for more distant points"""
    # Compute pairwise distances
    dists = torch.cdist(X1, X2, p=2)
    # Apply distance-based weighting
    weights = torch.exp(-max_weight * dists / dists.max())
    # Apply standard RBF transformation
    K = torch.exp(-gamma * dists**2)
    # Apply weights
    return K * weights

def train_rkhs_classifier(X_train, y_train, X_test, y_test, gamma=1.0, epochs=500, lr=0.1, device=None, mode=4):
    """
    Train a classifier in RKHS with different variants based on mode parameter.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        gamma: Initial kernel bandwidth parameter
        epochs: Number of training epochs
        lr: Learning rate
        device: Computing device (CPU/GPU)
        mode: Determines which variant to use:
            0: Original RKHS implementation
            1: Regularized RKHS
            2: Adaptive kernel scaling
            3: Random subsampling
            4: Weighted kernel
            5: Early stopping
            6: Combined approach
    
    Returns:
        best_acc: The accuracy of the model
    """
    N = X_train.shape[0]
    
    # Move data to device
    X_train = X_train.to(device)
    y_train = y_train.to(device)
    X_test = X_test.to(device)
    y_test = y_test.to(device)
    
    # Special preprocessing for certain modes
    if mode == 2:  # Adaptive kernel scaling
        adjusted_gamma = gamma * (10.0 / N)  # Will decrease as N increases
        gamma_param = nn.Parameter(torch.tensor(adjusted_gamma, device=device), requires_grad=False)
    elif mode == 3:  # Random subsampling
        max_points = 20
        if N > max_points:
            indices = torch.randperm(N)[:max_points]
            X_train = X_train[indices]
            y_train = y_train[indices]
            N = max_points
        gamma_param = nn.Parameter(torch.tensor(gamma, device=device), requires_grad=False)
    elif mode == 6:  # Combined approach
        max_points = 50
        if N > max_points:
            indices = torch.randperm(N)[:max_points]
            X_train = X_train[indices]
            y_train = y_train[indices]
            N = max_points
        adjusted_gamma = gamma * (10.0 / N)**0.5
        gamma_param = nn.Parameter(torch.tensor(adjusted_gamma, device=device), requires_grad=False)
    else:  # Default for other modes
        gamma_param = nn.Parameter(torch.tensor(gamma, device=device), requires_grad=False)
    
    # Initialize alpha parameter for all modes
    alpha = nn.Parameter(torch.zeros(N, 1, device=device))
    
    # Setup optimizer and loss
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD([gamma_param, alpha] if mode != 2 and mode != 6 else [alpha], lr=lr)
    
    # Early stopping variables for modes 5 and 6
    best_loss = float('inf')
    counter = 0
    patience = 10
    
    # Hyperparameters for specific modes
    reg_lambda = 0.1  # For modes 1 and 6
    max_weight = 5.0  # For mode 4
    
    # Training loop
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Compute kernel based on mode
        if mode == 4:  # Weighted kernel
            # Custom weighted kernel
            dists = torch.cdist(X_train, X_train, p=2)
            weights = torch.exp(-max_weight * dists / dists.max())
            K_train = torch.exp(-gamma_param * dists**2) * weights
        else:  # Standard RBF kernel for other modes
            dists = torch.cdist(X_train, X_train, p=2)
            K_train = torch.exp(-gamma_param * dists**2)
        
        logits = K_train @ alpha
        
        # Compute loss based on mode
        if mode == 1 or mode == 6:  # Regularized
            reg_loss = reg_lambda * torch.norm(alpha)**2
            loss = criterion(logits.squeeze(), y_train) + reg_loss
        else:  # Standard loss for other modes
            loss = criterion(logits.squeeze(), y_train)
        
        # Backward and optimization
        loss.backward()
        optimizer.step()
        
        # Ensure gamma stays positive for modes where it's optimized
        if mode != 2 and mode != 6:
            gamma_param.data.clamp_(min=1e-4)
        
        # Early stopping for modes 5 and 6
        if mode == 5 or mode == 6:
            if loss.item() < best_loss - 0.001:
                best_loss = loss.item()
                counter = 0
            else:
                counter += 1
                
            if counter >= patience:
                break
    
    # Evaluation
    with torch.no_grad():
        if mode == 4:  # Weighted kernel for testing
            dists = torch.cdist(X_test, X_train, p=2)
            weights = torch.exp(-max_weight * dists / dists.max())
            K_test = torch.exp(-gamma_param * dists**2) * weights
        else:  # Standard RBF kernel for other modes
            dists = torch.cdist(X_test, X_train, p=2)
            K_test = torch.exp(-gamma_param * dists**2)
        
        logits_test = K_test @ alpha
        probs = torch.sigmoid(logits_test.squeeze())
        
        # Original predictions
        preds_orig = (probs > 0.5).float()
        acc_orig = (preds_orig == y_test).float().mean().item()
        
        # Flipped predictions
        preds_flipped = (probs <= 0.5).float()
        acc_flipped = (preds_flipped == y_test).float().mean().item()
        
        # Decide which is better
        best_acc = max(acc_orig, acc_flipped)
    
    return best_acc

class TrainingLogger:
    """
    Logger class for tracking training progress and saving metrics.
    """
    def __init__(self, log_dir='./logs', experiment_name=None, config=None):
        """
        Initialize the training logger.
        
        Args:
            log_dir: Directory to save logs
            experiment_name: Name of the experiment (will be auto-generated if None)
            config: Dictionary of configuration parameters
        """
        if experiment_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            experiment_name = f"experiment_{timestamp}"
        
        self.log_dir = os.path.join(log_dir, experiment_name)
        os.makedirs(self.log_dir, exist_ok=True)
        
        self.metrics = {
            'iteration': [],
            'total_loss': [],
            'lap_loss': [],
            'pe_loss': [],
            'icl_loss': [],
            'accuracy': []
        }
        
        # Save configuration if provided
        if config is not None:
            with open(os.path.join(self.log_dir, 'config.json'), 'w') as f:
                json.dump(config, f, indent=2)
    
    def log(self, iteration, total_loss=None, lap_loss=None, pe_loss=None, icl_loss=None, accuracy=None):
        """
        Log training metrics for the current iteration.
        
        Args:
            iteration: Current training iteration
            total_loss: Total loss value
            lap_loss: Laplacian prediction loss
            pe_loss: Positional embedding loss
            icl_loss: In-context learning loss
            accuracy: Accuracy metric
        """
        self.metrics['iteration'].append(iteration)
        
        if total_loss is not None:
            self.metrics['total_loss'].append(total_loss)
        if lap_loss is not None:
            self.metrics['lap_loss'].append(lap_loss)
        if pe_loss is not None:
            self.metrics['pe_loss'].append(pe_loss)
        if icl_loss is not None:
            self.metrics['icl_loss'].append(icl_loss)
        if accuracy is not None:
            self.metrics['accuracy'].append(accuracy)
    
    def save(self):
        """Save the metrics to a file."""
        metrics_path = os.path.join(self.log_dir, 'metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        return metrics_path
    
    def plot_losses(self, save_fig=True):
        """
        Plot the training losses.
        
        Args:
            save_fig: Whether to save the figure to disk
            
        Returns:
            fig: The matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        if 'total_loss' in self.metrics and self.metrics['total_loss']:
            ax.plot(self.metrics['iteration'], self.metrics['total_loss'], 'o-', label='Total Loss')
        if 'lap_loss' in self.metrics and self.metrics['lap_loss']:
            ax.plot(self.metrics['iteration'], self.metrics['lap_loss'], 's-', label='Laplacian Loss')
        if 'pe_loss' in self.metrics and self.metrics['pe_loss']:
            ax.plot(self.metrics['iteration'], self.metrics['pe_loss'], 'd-', label='PE Loss')
        if 'icl_loss' in self.metrics and self.metrics['icl_loss']:
            ax.plot(self.metrics['iteration'], self.metrics['icl_loss'], '^-', label='ICL Loss')
        
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Loss')
        ax.set_title('Training Losses')
        ax.legend()
        ax.grid(True)
        
        if save_fig:
            fig_path = os.path.join(self.log_dir, 'losses.png')
            plt.savefig(fig_path)
            print(f"Loss plot saved to {fig_path}")
        
        return fig
    
    def plot_accuracy(self, save_fig=True):
        """
        Plot the training accuracy.
        
        Args:
            save_fig: Whether to save the figure to disk
            
        Returns:
            fig: The matplotlib figure
        """
        if 'accuracy' not in self.metrics or not self.metrics['accuracy']:
            return None
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(self.metrics['iteration'], self.metrics['accuracy'], 'o-', label='Accuracy')
        
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Accuracy')
        ax.set_title('Training Accuracy')
        ax.grid(True)
        
        if save_fig:
            fig_path = os.path.join(self.log_dir, 'accuracy.png')
            plt.savefig(fig_path)
            print(f"Accuracy plot saved to {fig_path}")
        
        return fig



import torch
import torch.nn as nn
import torch.nn.functional as F

class BatchLogisticRegression(nn.Module):
    """
    A vectorized implementation of logistic regression that processes all batches in parallel.
    """
    def __init__(self, input_dim, batch_size, device=None):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(batch_size, input_dim, 1, device=device))
        self.bias = nn.Parameter(torch.zeros(batch_size, 1, device=device))
        
    def forward(self, x):
        # x shape: [batch_size, n_samples, input_dim]
        # Reshape x for batch matrix multiplication
        # [batch_size, n_samples, input_dim] @ [batch_size, input_dim, 1] -> [batch_size, n_samples, 1]
        out = torch.bmm(x, self.weight)
        # Add bias: [batch_size, n_samples, 1] + [batch_size, 1, 1] -> [batch_size, n_samples, 1]
        out = out + self.bias.unsqueeze(1)
        return out.squeeze(-1)  # Shape: [batch_size, n_samples]

def train_vectorized_logistic_regression(X_train, y_train, X_test, y_test, epochs=500, lr=0.1, device=None):
    """
    Fully vectorized logistic regression that processes the entire batch in parallel.
    
    Args:
        X_train: Tensor of shape [batch_size, n_train_samples, features]
        y_train: Tensor of shape [batch_size, n_train_samples]
        X_test: Tensor of shape [batch_size, n_test_samples, features]
        y_test: Tensor of shape [batch_size, n_test_samples]
        epochs: Number of training epochs
        lr: Learning rate
        device: Computation device
        
    Returns:
        accuracies: Tensor of shape [batch_size] containing test accuracies
    """

    # Ensure all tensors are float type
    X_train = X_train.float()
    y_train = y_train.float()  # Ensure labels are float for BCE loss
    X_test = X_test.float()
    y_test = y_test.float()    # Ensure labels are float for comparison

    batch_size, _, input_dim = X_train.shape
    
    # Create a single model that handles all batches in parallel
    model = BatchLogisticRegression(input_dim, batch_size, device=device)
    model = model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    
    # print(device)
    import pdb
    # pdb.set_trace()
    # Train for specified number of epochs
    for epoch in range(epochs):
        optimizer.zero_grad()
        logits = model(X_train)  # Shape: [batch_size, n_train_samples]
        
        # Compute binary cross-entropy loss for each batch sample
        loss = F.binary_cross_entropy_with_logits(logits, y_train, reduction='none').mean(dim=1).sum()
        
        # Backward pass and optimization
        loss.backward()
        optimizer.step()
    
    # Evaluate on test set
    with torch.no_grad():
        logits_test = model(X_test)  # Shape: [batch_size, n_test_samples]
        probs = torch.sigmoid(logits_test)
        preds = (probs > 0.5).float()
        
        # Compute accuracy for each batch sample
        accuracies = (preds == y_test).float().mean(dim=1)
    
    return accuracies


def vectorized_rbf_kernel(X, Y, gamma):
    """
    Vectorized RBF kernel computation for batched data.
    
    Args:
        X: Tensor of shape [batch_size, n_samples_x, features]
        Y: Tensor of shape [batch_size, n_samples_y, features]
        gamma: Tensor of shape [batch_size] containing kernel bandwidth parameters
        
    Returns:
        K: Kernel matrix of shape [batch_size, n_samples_x, n_samples_y]
    """
    batch_size, n_x, feat_dim = X.shape
    _, n_y, _ = Y.shape
    
    # Reshape X to [batch_size, n_x, 1, feat_dim]
    X_expanded = X.unsqueeze(2)
    
    # Reshape Y to [batch_size, 1, n_y, feat_dim]
    Y_expanded = Y.unsqueeze(1)
    
    # Compute squared differences: [batch_size, n_x, n_y, feat_dim]
    squared_diff = (X_expanded - Y_expanded) ** 2
    
    # Sum over feature dimension: [batch_size, n_x, n_y]
    squared_dist = squared_diff.sum(dim=3)
    
    # Apply RBF kernel with batch-specific gamma
    # Reshape gamma to [batch_size, 1, 1] for broadcasting
    gamma_expanded = gamma.view(batch_size, 1, 1)
    
    # Compute kernel: [batch_size, n_x, n_y]
    K = torch.exp(-gamma_expanded * squared_dist)
    
    return K


class BatchRKHSClassifier(nn.Module):
    """
    A vectorized implementation of RKHS classifier that processes all batches in parallel.
    """
    def __init__(self, n_train_samples, batch_size, device=None):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(batch_size, device=device), requires_grad=True)
        self.alpha = nn.Parameter(torch.zeros(batch_size, n_train_samples, 1, device=device),True)
        
    def forward(self, X_train, X_test):
        # Compute kernel between test and train samples
        K = vectorized_rbf_kernel(X_test, X_train, self.gamma)  # [batch_size, n_test, n_train]
        
        # Matrix multiply with alpha coefficients
        # [batch_size, n_test, n_train] @ [batch_size, n_train, 1] -> [batch_size, n_test, 1]
        out = torch.bmm(K, self.alpha)
        
        return out.squeeze(-1)  # Shape: [batch_size, n_test]
# mode=3 all
# mode=0 torus

def train_vectorized_rkhs_classifier(X_train, y_train, X_test, y_test, 
                                     gamma=1.0, epochs=100, lr=0.1, device=None, mode=2):
    """
    Fully vectorized RKHS classifier that processes the entire batch in parallel,
    with different modes similar to the non-vectorized version.
    
    Args:
        X_train: Tensor of shape [batch_size, n_train_samples, features]
        y_train: Tensor of shape [batch_size, n_train_samples]
        X_test: Tensor of shape [batch_size, n_test_samples, features]
        y_test: Tensor of shape [batch_size, n_test_samples]
        gamma: Initial kernel bandwidth parameter
        epochs: Number of training epochs
        lr: Learning rate
        device: Computation device
        mode: Determines which variant to use:
            0: Original RKHS implementation
            1: Regularized RKHS
            2: Adaptive kernel scaling
            3: Random subsampling
            4: Weighted kernel
            5: Early stopping
            6: Combined approach
        
    Returns:
        best_accs: Tensor of shape [batch_size] containing best test accuracies
    """
    batch_size, n_train, feat_dim = X_train.shape
    
    # Ensure all tensors are float type
    X_train = X_train.float()
    y_train = y_train.float()  # Ensure labels are float for BCE loss
    X_test = X_test.float()
    y_test = y_test.float()    # Ensure labels are float for comparison

    # Special preprocessing for certain modes
    if mode == 2:  # Adaptive kernel scaling
        adjusted_gamma = gamma * (10.0 / n_train)  # Will decrease as n_train increases
        gamma_param = nn.Parameter(torch.tensor(adjusted_gamma, device=device).expand(batch_size).clone(), requires_grad=False)
    elif mode == 3:  # Random subsampling
        max_points = 20
        if n_train > max_points:
            # Create different random indices for each batch element
            batch_indices = []
            for b in range(batch_size):
                indices = torch.randperm(n_train, device=device)[:max_points]
                batch_indices.append(indices)
            
            # Stack indices for batched indexing
            batch_indices = torch.stack(batch_indices)  # [batch_size, max_points]
            
            # Create empty tensors for subsampled data
            X_train_new = torch.zeros(batch_size, max_points, feat_dim, device=device)
            y_train_new = torch.zeros(batch_size, max_points, device=device)
            
            # Fill with subsampled data
            for b in range(batch_size):
                X_train_new[b] = X_train[b, batch_indices[b]]
                y_train_new[b] = y_train[b, batch_indices[b]]
            
            X_train = X_train_new
            y_train = y_train_new
            n_train = max_points
            
        gamma_param = nn.Parameter(torch.tensor(gamma, device=device).expand(batch_size).clone(), requires_grad=False)
    elif mode == 6:  # Combined approach
        max_points = 50
        if n_train > max_points:
            # Similar subsampling as mode 3
            batch_indices = []
            for b in range(batch_size):
                indices = torch.randperm(n_train, device=device)[:max_points]
                batch_indices.append(indices)
            
            batch_indices = torch.stack(batch_indices)
            X_train_new = torch.zeros(batch_size, max_points, feat_dim, device=device)
            y_train_new = torch.zeros(batch_size, max_points, device=device)
            
            for b in range(batch_size):
                X_train_new[b] = X_train[b, batch_indices[b]]
                y_train_new[b] = y_train[b, batch_indices[b]]
            
            X_train = X_train_new
            y_train = y_train_new
            n_train = max_points
            
        adjusted_gamma = gamma * (10.0 / n_train)**0.5
        gamma_param = nn.Parameter(torch.tensor(adjusted_gamma, device=device).expand(batch_size).clone(), requires_grad=False)
    else:  # Default for other modes
        gamma_param = nn.Parameter(torch.ones(batch_size, device=device) * gamma, requires_grad=True)
    
    # Initialize alpha parameter for all modes - ensure we don't reference the same memory
    alpha = nn.Parameter(torch.zeros(batch_size, n_train, 1, device=device))
    
    # Define model parameters based on mode
    if mode == 2 or mode == 6:  # For modes where gamma is fixed
        params = [alpha]
    else:
        params = [gamma_param, alpha]
    
    # Setup optimizer and loss
    optimizer = torch.optim.SGD(params, lr=lr)
    
    # Early stopping variables for modes 5 and 6
    if mode == 5 or mode == 6:
        best_losses = torch.ones(batch_size, device=device) * float('inf')
        patience_counters = torch.zeros(batch_size, device=device, dtype=torch.int)
        patience = 10
        early_stopped = torch.zeros(batch_size, device=device, dtype=torch.bool)
    
    # Hyperparameters for specific modes
    reg_lambda = 0.1  # For modes 1 and 6
    max_weight = 5.0  # For mode 4
    
    # Training loop
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Compute kernel based on mode
        if mode == 4:  # Weighted kernel
            # Custom weighted kernel for each batch element
            dists = torch.cdist(X_train, X_train, p=2)  # [batch_size, n_train, n_train]
            
            # Apply distance-based weighting
            max_dists, _ = dists.max(dim=1, keepdim=True)
            max_dists, _ = max_dists.max(dim=2, keepdim=True)
            weights = torch.exp(-max_weight * dists / max_dists)
            
            # Apply standard RBF transformation with batch-specific gamma
            gamma_expanded = gamma_param.view(batch_size, 1, 1)  # [batch_size, 1, 1]
            K_train = torch.exp(-gamma_expanded * dists**2) * weights  # [batch_size, n_train, n_train]
        else:  # Standard RBF kernel for other modes
            dists = torch.cdist(X_train, X_train, p=2)  # [batch_size, n_train, n_train]
            gamma_expanded = gamma_param.view(batch_size, 1, 1)  # [batch_size, 1, 1]
            K_train = torch.exp(-gamma_expanded * dists**2)  # [batch_size, n_train, n_train]
        
        # Matrix multiply with alpha coefficients
        logits = torch.bmm(K_train, alpha).squeeze(-1)  # [batch_size, n_train]
        
        # Compute loss based on mode
        if mode == 1 or mode == 6:  # Regularized
            # Compute BCE loss
            bce_loss = F.binary_cross_entropy_with_logits(logits, y_train, reduction='none').mean(dim=1)  # [batch_size]
            
            # Add regularization for each batch element
            reg_loss = reg_lambda * torch.sum(alpha**2, dim=(1, 2)).squeeze()  # [batch_size]
            
            # Total loss
            batch_losses = bce_loss + reg_loss
            loss = batch_losses.sum()  # Scalar
        else:  # Standard loss for other modes
            batch_losses = F.binary_cross_entropy_with_logits(logits, y_train, reduction='none').mean(dim=1)  # [batch_size]
            loss = batch_losses.sum()  # Scalar
        
        # For early stopping modes, check if we should stop for some batch elements
        if mode == 5 or mode == 6:
            # Update best losses and patience counters
            improve_mask = batch_losses < best_losses - 0.001
            best_losses[improve_mask] = batch_losses[improve_mask]
            patience_counters[improve_mask] = 0
            patience_counters[~improve_mask] += 1
            
            # Mark batch elements that should early stop
            early_stopped = early_stopped | (patience_counters >= patience)
            
            # If all batch elements have early stopped, break
            if early_stopped.all():
                break
        
        # Backward and optimization
        loss.backward()
        optimizer.step()
        
        # Ensure gamma stays positive for modes where it's optimized
        if mode != 2 and mode != 6:
            with torch.no_grad():
                gamma_param.data.clamp_(min=1e-4)
    
    # Evaluation
    with torch.no_grad():
        # Compute kernel based on mode
        if mode == 4:  # Weighted kernel for testing
            # Compute distances between test and train points
            dists = torch.cdist(X_test, X_train, p=2)  # [batch_size, n_test, n_train]
            
            # Apply distance-based weighting
            max_dists, _ = dists.max(dim=1, keepdim=True)
            max_dists, _ = max_dists.max(dim=2, keepdim=True)
            weights = torch.exp(-max_weight * dists / max_dists)
            
            # Apply standard RBF transformation with batch-specific gamma
            gamma_expanded = gamma_param.view(batch_size, 1, 1)  # [batch_size, 1, 1]
            K_test = torch.exp(-gamma_expanded * dists**2) * weights  # [batch_size, n_test, n_train]
        else:  # Standard RBF kernel for other modes
            dists = torch.cdist(X_test, X_train, p=2)  # [batch_size, n_test, n_train]
            gamma_expanded = gamma_param.view(batch_size, 1, 1)  # [batch_size, 1, 1]
            K_test = torch.exp(-gamma_expanded * dists**2)  # [batch_size, n_test, n_train]
        
        # Matrix multiply with alpha coefficients
        logits_test = torch.bmm(K_test, alpha).squeeze(-1)  # [batch_size, n_test]
        probs = torch.sigmoid(logits_test)
        
        # Original predictions
        preds_orig = (probs > 0.5).float()
        acc_orig = (preds_orig == y_test).float().mean(dim=1)
        
        # Flipped predictions
        preds_flipped = (probs <= 0.5).float()
        acc_flipped = (preds_flipped == y_test).float().mean(dim=1)
        
        # Select the better accuracy for each batch element individually
        best_accs = torch.maximum(acc_orig, acc_flipped)
    
    return best_accs

# NEW: Non-batch implementation of logistic regression
class SingleLogisticRegression(nn.Module):
    """
    Standard implementation of logistic regression for a single dataset.
    """
    def __init__(self, input_dim, device=None):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(input_dim, 1, device=device))
        self.bias = nn.Parameter(torch.zeros(1, device=device))
        
    def forward(self, x):
        # x shape: [n_samples, input_dim]
        out = torch.mm(x, self.weight) + self.bias
        return out.squeeze(-1)  # Shape: [n_samples]

def train_individual_logistic_regression(X_train, y_train, X_test, y_test, epochs=500, lr=0.1, device=None):
    """
    Train individual logistic regression models for each item in the batch.
    
    Args:
        X_train: Tensor of shape [batch_size, n_train_samples, features]
        y_train: Tensor of shape [batch_size, n_train_samples]
        X_test: Tensor of shape [batch_size, n_test_samples, features]
        y_test: Tensor of shape [batch_size, n_test_samples]
        epochs: Number of training epochs
        lr: Learning rate
        device: Computation device
        
    Returns:
        accuracies: Tensor of shape [batch_size] containing test accuracies
    """
    # Convert to float
    X_train = X_train.float()
    y_train = y_train.float()
    X_test = X_test.float()
    y_test = y_test.float()
    
    batch_size, n_train, input_dim = X_train.shape
    accuracies = torch.zeros(batch_size, device=device)
    
    # Process each batch item individually
    for b in range(batch_size):
        # Extract data for this batch item
        X_train_b = X_train[b]  # [n_train_samples, features]
        y_train_b = y_train[b]  # [n_train_samples]
        X_test_b = X_test[b]    # [n_test_samples, features]
        y_test_b = y_test[b]    # [n_test_samples]
        
        # Create and train model
        model = SingleLogisticRegression(input_dim, device=device)
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
        
        # Training loop
        for epoch in range(epochs):
            optimizer.zero_grad()
            logits = model(X_train_b)
            loss = F.binary_cross_entropy_with_logits(logits, y_train_b, reduction='mean')
            loss.backward()
            optimizer.step()
        
        # Evaluate on test set
        with torch.no_grad():
            logits_test = model(X_test_b)
            preds = (torch.sigmoid(logits_test) > 0.5).float()
            accuracies[b] = (preds == y_test_b).float().mean()
    
    return accuracies

# Function for single RBF kernel computation
def rbf_kernel(X, Y, gamma):
    """
    Compute RBF kernel for a single dataset.
    
    Args:
        X: Tensor of shape [n_samples_x, features]
        Y: Tensor of shape [n_samples_y, features]
        gamma: Scalar bandwidth parameter
        
    Returns:
        K: Kernel matrix of shape [n_samples_x, n_samples_y]
    """
    # Compute squared distances
    n_x = X.size(0)
    n_y = Y.size(0)
    
    X_expanded = X.unsqueeze(1)  # [n_x, 1, feat_dim]
    Y_expanded = Y.unsqueeze(0)  # [1, n_y, feat_dim]
    
    squared_diff = (X_expanded - Y_expanded) ** 2  # [n_x, n_y, feat_dim]
    squared_dist = squared_diff.sum(dim=2)  # [n_x, n_y]
    
    # Apply RBF kernel
    K = torch.exp(-gamma * squared_dist)  # [n_x, n_y]
    
    return K

# Single RKHS classifier
class SingleRKHSClassifier(nn.Module):
    """
    Standard implementation of RKHS classifier for a single dataset.
    """
    def __init__(self, n_train_samples, device=None):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(1, device=device))
        self.alpha = nn.Parameter(torch.zeros(n_train_samples, 1, device=device))
        
    def forward(self, X_train, X_test):
        # Compute kernel between test and train samples
        K = rbf_kernel(X_test, X_train, self.gamma)  # [n_test, n_train]
        
        # Matrix multiply with alpha coefficients
        out = torch.mm(K, self.alpha)  # [n_test, 1]
        
        return out.squeeze(-1)  # [n_test]

def train_individual_rkhs_classifier(X_train, y_train, X_test, y_test, epochs=500, lr=0.1, device=None):
    """
    Train individual RKHS classifier models for each item in the batch.
    
    Args:
        X_train: Tensor of shape [batch_size, n_train_samples, features]
        y_train: Tensor of shape [batch_size, n_train_samples]
        X_test: Tensor of shape [batch_size, n_test_samples, features]
        y_test: Tensor of shape [batch_size, n_test_samples]
        epochs: Number of training epochs
        lr: Learning rate
        device: Computation device
        
    Returns:
        best_accs: Tensor of shape [batch_size] containing best test accuracies
    """
    X_train = X_train.float()
    y_train = y_train.float()
    X_test = X_test.float()
    y_test = y_test.float()
    
    batch_size, n_train, _ = X_train.shape
    best_accs = torch.zeros(batch_size, device=device)
    
    # Process each batch item individually
    for b in range(batch_size):
        # Extract data for this batch item
        X_train_b = X_train[b]  # [n_train_samples, features]
        y_train_b = y_train[b]  # [n_train_samples]
        X_test_b = X_test[b]    # [n_test_samples, features]
        y_test_b = y_test[b]    # [n_test_samples]
        
        # Create and train model
        model = SingleRKHSClassifier(n_train, device=device)
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
        
        # Training loop
        for epoch in range(epochs):
            optimizer.zero_grad()
            
            # Compute kernel between train samples
            K_train = rbf_kernel(X_train_b, X_train_b, model.gamma)  # [n_train, n_train]
            
            # Matrix multiply with alpha coefficients
            logits = torch.mm(K_train, model.alpha).squeeze(-1)  # [n_train]
            
            # Compute loss
            loss = F.binary_cross_entropy_with_logits(logits, y_train_b, reduction='mean')
            
            # Backward pass and optimization
            loss.backward()
            optimizer.step()
            
            # Ensure gamma stays positive
            with torch.no_grad():
                model.gamma.data.clamp_(min=1e-4)
        
        # Evaluate on test set with flipped predictions
        with torch.no_grad():
            # Forward pass with test data
            logits_test = model(X_train_b, X_test_b)  # [n_test]
            probs = torch.sigmoid(logits_test)
            
            # Using flipped predictions as in the original code
            preds_flipped = (probs <= 0.5).float()
            acc_flipped = (preds_flipped == y_test_b).float().mean()
            
            best_accs[b] = acc_flipped
    
    return best_accs