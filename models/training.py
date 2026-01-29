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


def train_logistic_regression(X_train, y_train, X_test, y_test, epochs=100, lr=0.1,device=None):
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
    model.to(device)
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(X_train)
        # optimizer.zero_grad()
        # import pdb
        # pdb.set_trace()
        loss = criterion(logits.squeeze(), y_train)
        loss.backward()  # Add retain_graph=True
        optimizer.step()
        # optimizer.zero()
        # print('1243')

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
    

def train_rkhs_classifier(X_train, y_train, X_test, y_test, gamma=1.0, epochs=1000, lr=0.1,device=None):
    """
    Train a classifier in the Reproducing Kernel Hilbert Space (RKHS).
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        gamma: Initial kernel bandwidth parameter
        epochs: Number of training epochs
        lr: Learning rate
        
    Returns:
        accuracy: Accuracy on test set
    """
    N = X_train.shape[0]
    # Initialize gamma as a learnable parameter
    gamma_param = torch.tensor(gamma, requires_grad=True).to(device)
    alpha = torch.zeros(N, 1, requires_grad=True).to(device)
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD([alpha, gamma_param], lr=lr)
    

    for _ in range(epochs):
        optimizer.zero_grad()
        # Compute kernel with current gamma
        K_train = rbf_kernel(X_train, X_train, gamma=gamma_param)
        logits = K_train @ alpha
        loss = criterion(logits.squeeze(), y_train)
        loss.backward()
        optimizer.step()
        # Ensure gamma stays positive
        gamma_param.data.clamp_(min=1e-4)

    with torch.no_grad():
        K_test = rbf_kernel(X_test, X_train, gamma=gamma_param)
        logits_test = K_test @ alpha
        probs = torch.sigmoid(logits_test.squeeze())
        preds = (probs > 0.5).float()
        acc = (preds == y_test).float().mean().item()
    return acc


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