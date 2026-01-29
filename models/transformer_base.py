import torch
from torch import nn

class TransformerBase(nn.Module):
    """
    Base class for all transformer models used in spectral learning.
    Provides common functionality and utilities.
    """
    def __init__(self, n_layer, n_head, n, d, k, var, device=None):
        """
        Initialize the base transformer model.
        
        Args:
            n_layer (int): Number of transformer layers.
            n_head (int): Number of attention heads.
            n (int): Number of nodes in the graph.
            d (int): Dimension of the input features.
            k (int): Number of additional features (e.g., for eigenvalues).
            var (float): Variance for parameter initialization.
            device (torch.device): Device to run the model on.
        """
        super().__init__()
        self.n_layer = n_layer
        self.n_head = n_head
        self.n = n
        self.d = d
        self.k = k
        self.var = var
        
        # Device handling
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
    
    def save_model(self, path):
        """
        Save the model to the specified path.
        
        Args:
            path (str): Path to save the model.
        """
        torch.save(self.state_dict(), path)
        print(f"Model saved to {path}")
    
    def load_model(self, path, map_location=None):
        """
        Load the model from the specified path.
        
        Args:
            path (str): Path to load the model from.
            map_location: Optional map location for the model.
        """
        if map_location is None:
            map_location = self.device
        
        try:
            self.load_state_dict(torch.load(path, map_location=map_location))
            print(f"Model loaded from {path}")
            return True
        except Exception as e:
            print(f"Failed to load model from {path}: {e}")
            return False


def clip_and_step(allparam, optimizer, clip_r=None):
    """
    Perform gradient clipping and optimization step.
    
    Args:
        allparam (nn.Parameter): Parameter to clip gradients for.
        optimizer (torch.optim.Optimizer): Optimizer to step.
        clip_r (float): Clipping threshold.
        
    Returns:
        float: Fraction of the gradient norm used if clipped, otherwise 1.0.
    """
    grad_all = allparam.grad
    norm_p = grad_all.norm().item()
    fraction = 1.0
    
    if clip_r is not None and norm_p > clip_r:
        grad_all.mul_(clip_r / norm_p)
        fraction = clip_r / norm_p
        
    optimizer.step()
    return fraction