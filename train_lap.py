#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script to train a transformer model to predict the Laplacian matrix.
"""

import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.optim import AdamW

from models.transformer_rbf import Transformer_RBF
from data.swiss_roll import generate_small_swiss_roll_in_3d, cache_or_compute_test_data
from utils.training import TrainingLogger
from utils.plot import plot_laplacian_comparison
from config.default_config import DATA_CONFIG, LAP_MODEL_CONFIG, MODEL_PATHS, RESULTS_PATHS


def train_transformer_to_predict_laplacian(
    n_samples=100,
    batch_size=750,
    scale_rbf=10,
    k_nn=6,
    seed=42,
    n_layer=1,
    n_head=2,
    var=0.1,
    lr=0.003,
    max_iters=101,
    stride=10,
    clip_r=1.0,
    k_feat=4,  # Number of additional features
    save_path=None,
    logger=None,
    device=None
):
    """
    Trains the Transformer_RBF model to predict the Laplacian matrix based on point coordinates.
    
    Args:
        n_samples (int): Number of samples per graph.
        batch_size (int): Number of graphs per batch.
        scale_rbf (float): Scale parameter for RBF kernel.
        k_nn (int): Number of nearest neighbors.
        seed (int): Random seed for reproducibility.
        n_layer (int): Number of Transformer layers.
        n_head (int): Number of attention heads.
        var (float): Variance for parameter initialization.
        lr (float): Learning rate.
        max_iters (int): Number of training iterations.
        stride (int): Frequency of logging progress.
        clip_r (float): Gradient clipping threshold.
        k_feat (int): Number of additional features.
        save_path (str): Path to save the trained model.
        logger: Training logger instance.
        device: Device to run the model on.
        
    Returns:
        model (Transformer_RBF): Trained Transformer model.
        losses (list): List of loss values per iteration.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Fix random seeds for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Initialize the Transformer_RBF model
    model = Transformer_RBF(n_layer, n_head, n=n_samples, d=n_samples, k=k_feat, var=var, device=device).to(device)

    # Initialize the optimizer
    optimizer = AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.001)

    # Allocate the data tensor Z
    Z = torch.zeros(batch_size, n_samples, 2 * n_samples + k_feat, device=device)

    def regenerate_batch(Z, base_seed=0):
        """Regenerates a batch of graphs with point coordinates and Laplacian matrices."""
        for b in range(batch_size):
            # Generate a small swiss roll graph
            L, xyz, _, _ = generate_small_swiss_roll_in_3d(
                n_samples=n_samples,
                scale_rbf=scale_rbf,
                k_nn=k_nn,
                seed=(base_seed + b),
                device=device
            )
            # Populate the B–branch with point coordinates (only first 3 entries per row)
            for row_idx in range(n_samples):
                Z[b, row_idx, 0:3] = torch.from_numpy(xyz[row_idx, :])
            
            # Populate the Laplacian part
            for row_idx in range(n_samples):
                Z[b, row_idx, n_samples:2 * n_samples] = L[row_idx, :]
            
            # Initialize additional features to zero
            Z[b, :, 2 * n_samples:2 * n_samples + k_feat] = 0.0

    # Initial data generation
    regenerate_batch(Z, base_seed=seed)

    # List to store loss values
    losses = []
    residual_lr = lr

    for t in range(max_iters):
        # Regenerate data every 10 iterations
        if (t > 0) and (t % 10 == 0):
            regenerate_batch(Z, base_seed=seed + 10000 * t)
            optimizer.param_groups[0]['lr'] = residual_lr
        
        # Learning rate schedule: halve lr every (max_iters/7) iterations after iteration 1
        if t % (int(max_iters / 7)) == 0 and t > 1:
            residual_lr *= 0.5

        model.train()
        optimizer.zero_grad()

        # Create an input copy (Z_in) that hides the Laplacian and additional features
        Z_in = Z.clone()
        Z_in[:, :, n_samples:2 * n_samples] = 0.0  # Zero out Laplacian part
        Z_in[:, :, 2 * n_samples:2 * n_samples + k_feat] = 0.0  # Zero out additional features

        # Forward pass: the model sees only the point coordinates
        Z_out = model(Z_in)  # Expected shape: [batch_size, n_samples, 2*n_samples + k_feat]

        # Extract the predicted and true Laplacian rows
        real_rows = Z[:, :, n_samples:2 * n_samples]      # True Laplacian rows
        pred_rows = Z_out[:, :, n_samples:2 * n_samples]  # Predicted Laplacian rows

        # Compute the Frobenius norm loss
        diff = pred_rows - real_rows
        frob_sq = diff.pow(2).sum(dim=[1, 2])  # Sum over all entries per sample
        loss = frob_sq.sqrt().mean()

        # Backpropagation
        loss.backward()

        # Gradient clipping and optimizer step
        gradnorm = model.allparam.grad.norm().item()
        fraction = 1.0
        if gradnorm > clip_r:
            model.allparam.grad.mul_(clip_r / gradnorm)
            fraction = clip_r / gradnorm
        optimizer.step()
        model.allparam.grad.zero_()

        # Record the loss
        losses.append(loss.item())
        
        # Log to logger if provided
        if logger is not None:
            logger.log(iteration=t, lap_loss=loss.item())

        # Logging progress
        if (t % stride == 0) or (t < 5):
            print(f"iter {t} | Loss: {loss.item():.6f}, gradnorm: {gradnorm:.4f}, fraction: {fraction:.4f}")

    # Save the model if a path is provided
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        model.save_model(save_path)
        
    # Save logger data if provided
    if logger is not None:
        logger.save()

    return model, losses


def test_laplacian_prediction(model, n_samples, scale_rbf, k_nn, test_seed, device=None, cache_dir=None):
    """
    Test the Laplacian prediction model on a new Swiss roll.
    
    Args:
        model: Trained Laplacian prediction model
        n_samples: Number of samples in test graph
        scale_rbf: Scale parameter for RBF kernel
        k_nn: Number of nearest neighbors
        test_seed: Seed for test data generation
        device: Device to run the test on
        cache_dir: Directory to cache test data
        
    Returns:
        frob_error: Frobenius norm error on test Laplacian
        L_test: True Laplacian
        pred_test_rows: Predicted Laplacian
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
    
    # Build a single-sample Z the same way as in training
    k_feat = model.k
    Z_test = torch.zeros(1, n_samples, 2 * n_samples + k_feat, device=device)
    for row_idx in range(n_samples):
        Z_test[0, row_idx, 0:3] = torch.from_numpy(xyz_test[row_idx, :])
        Z_test[0, row_idx, n_samples:2 * n_samples] = L_test[row_idx, :]
        Z_test[0, row_idx, 2 * n_samples:2 * n_samples + k_feat] = 0.0  # Initialize additional features

    # Zero out Laplacian and additional features from input
    Z_in_test = Z_test.clone()
    Z_in_test[:, :, n_samples:2 * n_samples] = 0.0
    Z_in_test[:, :, 2 * n_samples:2 * n_samples + k_feat] = 0.0

    # Run inference with the model
    model.eval()
    with torch.no_grad():
        Z_out_test = model(Z_in_test)
        pred_test_rows = Z_out_test[:, :, n_samples:2 * n_samples]  # predicted Laplacian
        real_test_rows = Z_test[:, :, n_samples:2 * n_samples]      # true Laplacian
        diff_test = pred_test_rows - real_test_rows
        frob_test = diff_test.pow(2).sum(dim=[1, 2]).sqrt().mean().item()

    return frob_test, L_test, pred_test_rows[0], xyz_test, labels_test


def main():
    parser = argparse.ArgumentParser(description="Train Laplacian Prediction Transformer")
    
    # Data generation parameters
    parser.add_argument("--n_samples", type=int, default=DATA_CONFIG["n_samples"], 
                        help="Number of samples per graph")
    parser.add_argument("--batch_size", type=int, default=DATA_CONFIG["batch_size"], 
                        help="Number of graphs per batch")
    parser.add_argument("--scale_rbf", type=float, default=DATA_CONFIG["scale_rbf"], 
                        help="Scale parameter for RBF kernel")
    parser.add_argument("--k_nn", type=int, default=DATA_CONFIG["k_nn"], 
                        help="Number of nearest neighbors")
    parser.add_argument("--seed", type=int, default=DATA_CONFIG["seed"], 
                        help="Random seed for training")
    parser.add_argument("--test_seed", type=int, default=DATA_CONFIG["test_seed"], 
                        help="Random seed for testing")
    
    # Model parameters
    parser.add_argument("--n_layer", type=int, default=LAP_MODEL_CONFIG["n_layer"], 
                        help="Number of transformer layers")
    parser.add_argument("--n_head", type=int, default=LAP_MODEL_CONFIG["n_head"], 
                        help="Number of attention heads")
    parser.add_argument("--var", type=float, default=LAP_MODEL_CONFIG["var"], 
                        help="Variance for parameter initialization")
    parser.add_argument("--lr", type=float, default=LAP_MODEL_CONFIG["lr"], 
                        help="Learning rate")
    parser.add_argument("--max_iters", type=int, default=LAP_MODEL_CONFIG["max_iters"], 
                        help="Number of training iterations")
    parser.add_argument("--stride", type=int, default=LAP_MODEL_CONFIG["stride"], 
                        help="Frequency of logging progress")
    parser.add_argument("--clip_r", type=float, default=LAP_MODEL_CONFIG["clip_r"], 
                        help="Gradient clipping threshold")
    parser.add_argument("--k_feat", type=int, default=LAP_MODEL_CONFIG["k_feat"], 
                        help="Number of additional features")
    
    # File paths
    parser.add_argument("--model_path", type=str, default=MODEL_PATHS["lap_model"], 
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
    experiment_name = f"lap_model_n{args.n_samples}_k{args.k_nn}_batch{args.batch_size}_layer{args.n_layer}_head{args.n_head}"
    logger = TrainingLogger(
        log_dir=args.log_dir,
        experiment_name=experiment_name,
        config=vars(args)
    )
    
    # Either load or train the model
    if args.load_model and os.path.exists(args.model_path):
        print(f"Loading model from {args.model_path}")
        model = Transformer_RBF(
            args.n_layer, args.n_head, n=args.n_samples, d=args.n_samples, 
            k=args.k_feat, var=args.var, device=device
        )
        model.load_model(args.model_path, map_location=device)
    else:
        print("Training Laplacian prediction model...")
        model, losses = train_transformer_to_predict_laplacian(
            n_samples=args.n_samples,
            batch_size=args.batch_size,
            scale_rbf=args.scale_rbf,
            k_nn=args.k_nn,
            seed=args.seed,
            n_layer=args.n_layer,
            n_head=args.n_head,
            var=args.var,
            lr=args.lr,
            max_iters=args.max_iters,
            stride=args.stride,
            clip_r=args.clip_r,
            k_feat=args.k_feat,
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
        frob_error, L_test, pred_L, xyz_test, labels_test = test_laplacian_prediction(
            model=model,
            n_samples=args.n_samples,
            scale_rbf=args.scale_rbf,
            k_nn=args.k_nn,
            test_seed=args.test_seed,
            device=device,
            cache_dir=args.cache_dir
        )
        
        print(f"Frobenius error on test Laplacian = {frob_error:.6f}")
        
        # Plot test results
        if not args.skip_plot:
            # Plot Laplacian comparison
            laplacian_fig_path = os.path.join(args.figure_dir, f"{experiment_name}_laplacian_comparison.png")
            plot_laplacian_comparison(
                L_test.cpu().numpy(), 
                pred_L.cpu().numpy(),
                title=f"Laplacian Comparison (Frobenius Error: {frob_error:.4f})",
                save_path=laplacian_fig_path
            )
            
            # Plot the 3D Swiss roll test data
            from utils.plot import plot_swiss_roll_3d
            swiss_roll_fig_path = os.path.join(args.figure_dir, f"{experiment_name}_swiss_roll_3d.png")
            plot_swiss_roll_3d(
                xyz_test, 
                labels_test,
                title=f"Test Swiss Roll in 3D (z=1 plane, seed={args.test_seed})",
                save_path=swiss_roll_fig_path
            )
    
    print("Done!")


if __name__ == "__main__":
    main()