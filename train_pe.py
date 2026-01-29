#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script to train a transformer model to predict positional encodings (eigenvectors).
"""



import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.optim import AdamW

from models.transformer_e import Transformer_E
from data.swiss_roll import generate_weighted_swiss_roll_graph, cache_or_compute_test_data
from utils.training import L_ev_loss
from utils.training import TrainingLogger
from utils.plot import plot_eigenvector_comparison
from config.default_config import DATA_CONFIG, PE_MODEL_CONFIG, MODEL_PATHS, RESULTS_PATHS


def train_pe_transformer(
    n_samples=100,
    batch_size=750,
    k_values=10,
    n_layer=6,
    n_head=4,
    var=0.1,
    lr=0.004,
    max_iters=301,
    stride=10,
    clip_r=1.0,
    k_feat=4,
    seed=42,
    save_path=None,
    logger=None,
    device=None
):
    """
    Train the Positional Encoding (PE) Transformer model.
    
    Args:
        n_samples (int): Number of samples per graph
        batch_size (int): Number of graphs per batch
        k_values (int or list): Number(s) of nearest neighbors
        n_layer (int): Number of transformer layers
        n_head (int): Number of attention heads
        var (float): Variance for parameter initialization
        lr (float): Learning rate
        max_iters (int): Number of training iterations
        stride (int): Frequency of logging progress
        clip_r (float): Gradient clipping threshold
        k_feat (int): Number of eigenvector features
        seed (int): Random seed for reproducibility
        save_path (str): Path to save the trained model
        logger: Training logger instance
        device: Device to run the model on
        
    Returns:
        model (Transformer_E): Trained transformer model
        losses (list): List of loss values
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Fix random seeds for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Compute the maximum number of edges
    if isinstance(k_values, int):
        k_values = [k_values]
    max_k = max(k_values)
    max_edges = n_samples * max_k
    
    n_nodes = n_samples
    d = n_samples
    
    # Initialize the Transformer model
    model = Transformer_E(n_layer, n_head, n=n_nodes, d=d, k=k_feat, var=var, device=device).to(device)
    
    # Initialize the optimizer
    optimizer = AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.001)
    
    # Allocate the data tensor Z
    Z = torch.zeros([batch_size, n_nodes, 2*n_nodes + k_feat], device=device)
    
    def generate_batch_swiss_roll_graphs(Z, base_seed=0):
        """
        Generate a batch of Swiss roll graphs.
        
        Structure of Z:
        - Normalized Laplacian in Z[:, :, :n]
        - Adjacency in Z[:, :, n:2n]
        - Eigenvectors in Z[:, :, 2n:]
        """
        for i in range(batch_size):
            # Use the iteration number or base_seed + i as the seed
            seed = base_seed + i
            
            adj, L_test, eigenvals, eigenvecs = generate_weighted_swiss_roll_graph(
                n_samples=n_samples,
                scale=10,
                k=k_values[0],
                seed=seed,
                return_extra=False,
                device=device
            )

            # Select and normalize eigenvectors
            eigenvecs_selected = eigenvecs[:, :k_feat]
            eigenvecs_selected /= (np.linalg.norm(eigeigenvecs_selectedenvecs_selected, axis=1, keepdims=True) + 1e-10)
            eigenvecs_selected = torch.from_numpy(eigenvecs_selected).float().to(device)

            # Fill Z
            Z[i, :, :n_nodes] = L_test                     # [n, n], normalized Laplacian
            Z[i, :, n_nodes:2*n_nodes] = adj.to(device)   # [n, n]
            Z[i, :, 2*n_nodes:] = eigenvecs_selected      # [n, k_feat]
    
    # Initial data generation
    generate_batch_swiss_roll_graphs(Z, base_seed=seed)
    
    # For learning rate scheduling
    residual_lr = lr
    
    # List to store loss values
    losses = []
    
    # Eigenvector indices to compute loss over
    eigen_indices = list(range(0, k_feat))  # eigenvectors 1 to k_feat
    
    for t in range(max_iters):
        # Learning rate scheduling
        optimizer.param_groups[0]['lr'] = residual_lr
        if t % (int(max_iters/7)) == 0 and t > 1:
            residual_lr = residual_lr * 0.5
        
        # Regenerate data every 10 iterations
        if t % 10 == 0 and t > 0:
            generate_batch_swiss_roll_graphs(Z, base_seed=seed + t*batch_size)
        
        # Whether to visualize this iteration
        visualize = (t % stride == 0)
        
        # Choose which eigenvectors to focus on (start with just the first, then add more)
        cur_inds = [0] if t < 1 else eigen_indices
        
        # Compute loss
        loss = L_ev_loss(model, Z, inds=cur_inds, k=k_feat, visualize=visualize, t=t)
        
        # Backpropagation and optimization
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        grad_norm = model.allparam.grad.norm().item()
        fraction = 1.0
        if grad_norm > clip_r:
            model.allparam.grad.mul_(clip_r / grad_norm)
            fraction = clip_r / grad_norm
        
        optimizer.step()
        
        # Store loss
        losses.append(loss.item())
        
        # Log to logger if provided
        if logger is not None:
            logger.log(iteration=t, pe_loss=loss.item())
        
        # Print progress
        if t % stride == 0 or t < 5:
            print(f'iter {t} | Loss: {loss.item():.3f}, gradnorm: {grad_norm:.2f}, fraction: {fraction:.4f}')
    
    # Save the model if a path is provided
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        model.save_model(save_path)
    
    # Save logger data if provided
    if logger is not None:
        logger.save()
    
    return model, losses


def test_pe_transformer(model, n_samples, scale_rbf, k_nn, k_feat, test_seed, device=None, cache_dir=None):
    """
    Test the PE transformer by comparing predicted eigenvectors with ground truth.
    
    Args:
        model: Trained PE transformer model
        n_samples: Number of samples in test graph
        scale_rbf: Scale parameter for RBF kernel
        k_nn: Number of nearest neighbors
        k_feat: Number of eigenvector features
        test_seed: Seed for test data generation
        device: Device to run the test on
        cache_dir: Directory to cache test data
        
    Returns:
        mse_error: Mean squared error on eigenvector prediction
        pred_eigenvecs: Predicted eigenvectors
        real_eigenvecs: Ground truth eigenvectors
        L_test: True Laplacian
        xyz_test: 3D coordinates of test points
        labels_test: Labels of test points
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Get test data (either cached or newly generated)
    if cache_dir is not None:
        L_test, xyz_test, labels_test, _ = cache_or_compute_test_data(
            n_samples=n_samples,
            scale_rbf=scale_rbf,
            k_nn=k_nn,
            test_seed=test_seed,
            cache_dir=cache_dir,
            device=device
        )
    else:
        L_test, xyz_test, labels_test, _ = generate_small_swiss_roll_in_3d(
            n_samples=n_samples,
            scale_rbf=scale_rbf,
            k_nn=k_nn,
            seed=test_seed,
            device=device
        )
    
    # Compute real eigenvectors of the Laplacian
    _, real_eigenvecs = torch.linalg.eigh(L_test)
    real_eigenvecs = real_eigenvecs[:, :k_feat].cpu().numpy()
    
    # Create test input tensor Z
    Z_test = torch.zeros(1, n_samples, 2 * n_samples + k_feat, device=device)
    Z_test[0, :, :n_samples] = L_test
    
    # Pass through the model
    model.eval()
    with torch.no_grad():
        Z_out = model(Z_test)
        
        # Extract predicted eigenvectors
        pred_eigenvecs = Z_out[0, :, -k_feat:].cpu().numpy()
        
        # Normalize both sets of eigenvectors
        real_eigenvecs_norm = real_eigenvecs / np.linalg.norm(real_eigenvecs, axis=0, keepdims=True)
        pred_eigenvecs_norm = pred_eigenvecs / np.linalg.norm(pred_eigenvecs, axis=0, keepdims=True)
        
        # Compute mean squared error (accounting for sign ambiguity)
        mse_per_ev = []
        for i in range(k_feat):
            err_pos = np.mean((pred_eigenvecs_norm[:, i] - real_eigenvecs_norm[:, i])**2)
            err_neg = np.mean((-pred_eigenvecs_norm[:, i] - real_eigenvecs_norm[:, i])**2)
            mse_per_ev.append(min(err_pos, err_neg))
        
        mse_error = np.mean(mse_per_ev)
    
    return mse_error, pred_eigenvecs, real_eigenvecs, L_test, xyz_test, labels_test


def main():
    parser = argparse.ArgumentParser(description="Train Positional Encoding Transformer")
    
    # Data generation parameters
    parser.add_argument("--n_samples", type=int, default=DATA_CONFIG["n_samples"], 
                        help="Number of samples per graph")
    parser.add_argument("--batch_size", type=int, default=DATA_CONFIG["batch_size"], 
                        help="Number of graphs per batch")
    parser.add_argument("--k_nn", type=int, default=DATA_CONFIG["k_nn"], 
                        help="Number of nearest neighbors")
    parser.add_argument("--scale_rbf", type=float, default=DATA_CONFIG["scale_rbf"], 
                        help="Scale parameter for RBF kernel")
    parser.add_argument("--seed", type=int, default=DATA_CONFIG["seed"], 
                        help="Random seed for training")
    parser.add_argument("--test_seed", type=int, default=DATA_CONFIG["test_seed"], 
                        help="Random seed for testing")
    
    # Model parameters
    parser.add_argument("--n_layer", type=int, default=PE_MODEL_CONFIG["n_layer"], 
                        help="Number of transformer layers")
    parser.add_argument("--n_head", type=int, default=PE_MODEL_CONFIG["n_head"], 
                        help="Number of attention heads")
    parser.add_argument("--var", type=float, default=PE_MODEL_CONFIG["var"], 
                        help="Variance for parameter initialization")
    parser.add_argument("--lr", type=float, default=PE_MODEL_CONFIG["lr"], 
                        help="Learning rate")
    parser.add_argument("--max_iters", type=int, default=PE_MODEL_CONFIG["max_iters"], 
                        help="Number of training iterations")
    parser.add_argument("--stride", type=int, default=PE_MODEL_CONFIG["stride"], 
                        help="Frequency of logging progress")
    parser.add_argument("--clip_r", type=float, default=PE_MODEL_CONFIG["clip_r"], 
                        help="Gradient clipping threshold")
    parser.add_argument("--k_feat", type=int, default=PE_MODEL_CONFIG["k_feat"], 
                        help="Number of eigenvector features")
    
    # File paths
    parser.add_argument("--model_path", type=str, default=MODEL_PATHS["pe_model"], 
                        help="Path to save/load the model")
    parser.add_argument("--log_dir", type=str, default=RESULTS_PATHS["log_dir"], 
                        help="Directory to save logs")
    parser.add_argument("--figure_dir", type=str, default=RESULTS_PATHS["figure_dir"], 
                        help="Directory to save figures")
    parser.add_argument("--cache_dir", type=str, default=RESULTS_PATHS["cache_dir"], 
                        help="Directory to cache test data")
    
    # Action flags
    parser.add_argument("--load_model", action="store_true", help="Load saved model instead of training")
    parser.add_argument("--skip_test", action="store_true", help="Skip testing phase")
    parser.add_argument("--skip_plot", action="store_true", help="Skip plotting results")
    
    args = parser.parse_args()
    
    # Create directories if they don't exist
    os.makedirs(os.path.dirname(args.model_path), exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.figure_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    
    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Set up logger
    experiment_name = f"pe_model_n{args.n_samples}_k{args.k_nn}_batch{args.batch_size}_layer{args.n_layer}_head{args.n_head}"
    logger = TrainingLogger(
        log_dir=args.log_dir,
        experiment_name=experiment_name,
        config=vars(args)
    )
    
    # Either load or train the model
    if args.load_model and os.path.exists(args.model_path):
        print(f"Loading model from {args.model_path}")
        model = Transformer_E(
            args.n_layer, args.n_head, n=args.n_samples, d=args.n_samples, 
            k=args.k_feat, var=args.var, device=device
        )
        model.load_model(args.model_path, map_location=device)
    else:
        print("Training Positional Encoding transformer...")
        model, losses = train_pe_transformer(
            n_samples=args.n_samples,
            batch_size=args.batch_size,
            k_values=args.k_nn,
            n_layer=args.n_layer,
            n_head=args.n_head,
            var=args.var,
            lr=args.lr,
            max_iters=args.max_iters,
            stride=args.stride,
            clip_r=args.clip_r,
            k_feat=args.k_feat,
            seed=args.seed,
            save_path=args.model_path,
            logger=logger,
            device=device
        )
        
        # Plot training losses
        if not args.skip_plot:
            logger.plot_losses(save_fig=True)
    
    # Testing phase
    if not args.skip_test:
        print(f"\nTesting on a new Swiss roll (seed={args.test_seed})...")
        mse_error, pred_eigenvecs, real_eigenvecs, L_test, xyz_test, labels_test = test_pe_transformer(
            model=model,
            n_samples=args.n_samples,
            scale_rbf=args.scale_rbf,
            k_nn=args.k_nn,
            k_feat=args.k_feat,
            test_seed=args.test_seed,
            device=device,
            cache_dir=args.cache_dir
        )
        
        print(f"Mean squared error on eigenvector prediction = {mse_error:.6f}")
        
        # Plot test results
        if not args.skip_plot:
            # Plot eigenvector comparison
            eigenvec_fig_path = os.path.join(args.figure_dir, f"{experiment_name}_eigenvector_comparison.png")
            plot_eigenvector_comparison(
                real_eigenvecs, 
                pred_eigenvecs,
                k=args.k_feat,
                title=f"Eigenvector Comparison (MSE: {mse_error:.4f})",
                save_path=eigenvec_fig_path
            )
            
            # Plot the 3D Swiss roll test data with eigenvector coloring
            from utils.plot import plot_swiss_roll_3d
            swiss_roll_fig_path = os.path.join(args.figure_dir, f"{experiment_name}_swiss_roll_colored_by_ev1.png")
            
            # Normalize first eigenvector for coloring
            ev1_norm = (pred_eigenvecs[:, 0] - pred_eigenvecs[:, 0].min()) / (pred_eigenvecs[:, 0].max() - pred_eigenvecs[:, 0].min())
            
            plot_swiss_roll_3d(
                xyz_test, 
                ev1_norm,
                title=f"Swiss Roll Colored by First Predicted Eigenvector",
                save_path=swiss_roll_fig_path
            )
    
    print("Done!")


if __name__ == "__main__":
    main()