#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script to train an In-Context Learning (ICL) model for graph-based classification.
"""

import os
import sys
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.optim import AdamW

from models.icl import InContextClassifier
from models.transformer_e import Transformer_E
from models.transformer_rbf import Transformer_RBF
from data.swiss_roll import generate_weighted_swiss_roll_graph, gen_random_data
from data.swiss_roll import generate_small_swiss_roll_in_3d, cache_or_compute_test_data
from utils.training import TrainingLogger, train_logistic_regression, train_rkhs_classifier
from utils.plot import plot_accuracy_vs_context, plot_embedding_comparison, plot_multiple_accuracies
from config.default_config import DATA_CONFIG, PE_MODEL_CONFIG, ICL_MODEL_CONFIG, MODEL_PATHS, RESULTS_PATHS, EVAL_CONFIG


def generate_in_context_swiss_roll_graphs(Z, batch_size, n_samples, k_values, max_edges, 
                                          base_seed=0, k_feat=4, label_percent=100, context_size=0, 
                                          model=None, use_exact_ev=False, device=None):
    """
    Generate data for in-context learning, either using predicted or exact eigenvectors.
    
    Args:
        Z: Tensor to store the graph data
        batch_size: Number of graphs to generate
        n_samples: Number of nodes per graph
        k_values: Number of nearest neighbors
        max_edges: Maximum number of edges
        base_seed: Base random seed
        k_feat: Number of eigenvector features
        label_percent: Percentage of labeled nodes
        context_size: Number of context nodes
        model: PE transformer model (if use_exact_ev=False)
        use_exact_ev: Whether to use exact eigenvectors
        device: Device for computations
        
    Returns:
        embedding: Node embeddings
        labels: Node labels
        labeled_indices: Indices of labeled nodes
        context_indices: Indices of context nodes
        query_indices: Indices of query nodes
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    assert label_percent > 0 and label_percent <= 100
    n_labeled = int(n_samples * label_percent / 100)
    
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
            return_extra=False,
            device=device
        )

        # Use the normalized Laplacian directly
        lap = L_test.to(device)  # L_test is the normalized Laplacian
        
        # Select and normalize eigenvectors
        eigenvecs_selected = eigenvecs[:, :k_feat]
        eigenvecs_selected /= (np.linalg.norm(eigenvecs_selected, axis=1, keepdims=True) + 1e-10)
        eigenvecs_selected = torch.from_numpy(eigenvecs_selected).float().to(device)

        # Fill Z
        Z[i, :, :n_samples] = lap                    # [n, n], normalized Laplacian
        Z[i, :, n_samples:2*n_samples] = adj.to(device)   # [n, n]
        Z[i, :, 2*n_samples:] = eigenvecs_selected      # [n, k_feat]        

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
    t, data = gen_random_data(batch_size, n_samples, type='swissroll')
    data = data.to(device)
    labels = torch.from_numpy(np.where(t.cpu().numpy() < np.median(t.cpu().numpy()), 1, 0)).to(device)
    
    # Get labeled indices
    labeled_indices = torch.stack([torch.randperm(n_samples)[:n_labeled] for _ in range(batch_size)]).to(device)
    labeled_data = labels.gather(-1, labeled_indices)
    
    # Get context indices
    context_indices = torch.stack([torch.randperm(n_labeled)[:context_size] for _ in range(batch_size)]).to(device)
    
    all_indices = torch.arange(n_labeled).expand(batch_size, n_labeled).to(device)  # Shape [B, n_labeled]

    # Create a mask for indices present in the input tensor
    mask = torch.zeros(batch_size, n_labeled, dtype=torch.bool).to(device)
    mask.scatter_(1, context_indices, True)
            
    # Invert the mask to get query indices
    query_indices = all_indices[~mask].view(batch_size, n_labeled - context_size).to(device)  # Shape [B, n_labeled - context_size]
    
    return embedding, labeled_data, labeled_indices, context_indices, query_indices


def train_icl_fixed_pe(batch_size=750, n_samples=100, k_values=10, n_layer=2, lr=0.004, 
                      max_iters=101, k_feat=4, label_percent=100, context_size=99, 
                      kernel='linear', use_exact_ev=False, pe_model=None, save_path=None,
                      seed=42, logger=None, device=None):
    """
    Train the In-Context Learning model using fixed PE embeddings.
    
    Args:
        batch_size: Number of graphs per batch
        n_samples: Number of nodes per graph
        k_values: Number of nearest neighbors
        n_layer: Number of transformer layers
        lr: Learning rate
        max_iters: Number of training iterations
        k_feat: Number of eigenvector features
        label_percent: Percentage of labeled nodes
        context_size: Number of context nodes
        kernel: Kernel type for ICL
        use_exact_ev: Whether to use exact eigenvectors
        pe_model: PE transformer model (if use_exact_ev=False)
        save_path: Path to save the trained model
        seed: Random seed
        logger: Training logger instance
        device: Device for computations
        
    Returns:
        icl_model: Trained ICL model
        icl_losses: List of loss values
        icl_acc: List of accuracy values
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Fix random seeds for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    query_size = n_samples - context_size
    pe_dim = k_feat
    
    # Compute the maximum number of edges
    max_k = max(k_values if isinstance(k_values, (list, tuple)) else [k_values])
    max_edges = n_samples * max_k  # Each node connects to k neighbors
    
    n_nodes = n_samples
    d = n_samples

    # Initialize model
    icl_model = InContextClassifier(
        n_layers=n_layer, 
        n_categories=2, 
        kernel=kernel, 
        pe_dim=pe_dim,
        device=device
    ).to(device)
    
    # Define optimizer (focus on core learnable parameters)
    icl_optimizer = AdamW([{'params': [icl_model.alpha, icl_model.kernel_param]}], 
                         lr=lr, betas=(0.9, 0.99), weight_decay=0.001)

    # Tensor to store graph data
    Z = torch.zeros([batch_size, n_nodes, 2*n_nodes + k_feat], device=device)
    
    # Initial data generation
    predicted_embedding, labels, labeled_indices, context_indices, query_indices = generate_in_context_swiss_roll_graphs(
        Z, batch_size, n_samples, k_values, max_edges, 
        base_seed=seed, k_feat=k_feat, label_percent=label_percent, context_size=context_size, 
        model=pe_model, use_exact_ev=use_exact_ev, device=device
    )
    
    residual_lr = lr
    icl_losses = []
    icl_acc = []
    
    for t in range(max_iters):
        # Learning rate scheduling
        icl_optimizer.param_groups[0]['lr'] = residual_lr
        if t % (int(max_iters/7)) == 0 and t > 1:
            residual_lr = residual_lr * 0.5
    
        # Regenerate data every 10 iterations
        if t % 10 == 0 and t > 0:
            predicted_embedding, labels, labeled_indices, context_indices, query_indices = generate_in_context_swiss_roll_graphs(
                Z, batch_size, n_samples, k_values, max_edges, 
                base_seed=seed + t*batch_size, k_feat=k_feat, label_percent=label_percent, context_size=context_size, 
                model=pe_model, use_exact_ev=use_exact_ev, device=device
            )
        
        # Forward pass and loss computation
        total_loss, contextual_loss, query_loss, query_accuracy, query_pred_labels = icl_model.train_step(
            predicted_embedding, labels, labeled_indices, context_indices, query_indices
        )
        
        # Backpropagation and optimization
        icl_optimizer.zero_grad()
        query_loss.backward()
        icl_optimizer.step()
    
        # Store loss and accuracy
        icl_losses.append(query_loss.item())
        icl_acc.append(query_accuracy.item())
        
        # Log to logger if provided
        if logger is not None:
            logger.log(iteration=t, icl_loss=query_loss.item(), accuracy=query_accuracy.item())
    
        # Print progress
        if t % 10 == 0 or t < 5:
            print(f'iter {t} | Loss: {query_loss.item():.3f} | Accuracy: {query_accuracy.item():.3f}')
    
    # Save the model if a path is provided
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        icl_model.save_model(save_path)
        print(f"Model saved to {save_path}")
    
    # Save logger data if provided
    if logger is not None:
        logger.save()

    return icl_model, icl_losses, icl_acc


def test_icl_model(icl_model, pe_model, n_samples, scale_rbf, k_nn, k_feat, test_seed, 
                  context_sizes, use_exact_ev=False, device=None, cache_dir=None):
    """
    Test the ICL model on a new Swiss roll graph with varying numbers of context nodes.
    
    Args:
        icl_model: Trained ICL model
        pe_model: PE transformer model (if use_exact_ev=False)
        n_samples: Number of nodes per graph
        scale_rbf: Scale parameter for RBF kernel
        k_nn: Number of nearest neighbors
        k_feat: Number of eigenvector features
        test_seed: Seed for test data generation
        context_sizes: List of context sizes to test
        use_exact_ev: Whether to use exact eigenvectors
        device: Device for computations
        cache_dir: Directory to cache test data
        
    Returns:
        acc_results: Dictionary mapping context size to accuracy
        embedding: Node embeddings
        xyz_test: 3D coordinates of test points
        labels_test: Test labels
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Get or compute test data
    if cache_dir is not None:
        L_test, xyz_test, labels_test, adjacency_test = cache_or_compute_test_data(
            n_samples=n_samples,
            scale_rbf=scale_rbf,
            k_nn=k_nn,
            test_seed=test_seed,
            cache_dir=cache_dir,
            device=device
        )
    else:
        L_test, xyz_test, labels_test, adjacency_test = generate_small_swiss_roll_in_3d(
            n_samples=n_samples,
            scale_rbf=scale_rbf,
            k_nn=k_nn,
            seed=test_seed,
            device=device
        )
    
    # Compute eigenvectors
    _, eigenvecs_torch = torch.linalg.eigh(L_test)
    eigenvecs = eigenvecs_torch.cpu().numpy()
    
    # Select and normalize eigenvectors
    eigenvecs_selected = eigenvecs[:, :k_feat]
    eigenvecs_selected /= (np.linalg.norm(eigenvecs_selected, axis=1, keepdims=True) + 1e-10)
    
    # Create Z tensor for PE model input
    Z = torch.zeros([1, n_samples, 2*n_samples + k_feat], device=device)
    Z[0, :, :n_samples] = L_test
    Z[0, :, n_samples:2*n_samples] = torch.tensor(adjacency_test, device=device)
    Z[0, :, 2*n_samples:] = torch.tensor(eigenvecs_selected, device=device)
    
    # Get embedding either from exact eigenvectors or predicted by PE model
    if use_exact_ev:
        embedding = torch.tensor(eigenvecs_selected, device=device).unsqueeze(0)
    else:
        # Make predictions with PE transformer
        pe_model.eval()
        with torch.no_grad():
            output = pe_model(Z)  # Shape: [1, n_samples, d + (n+k)]
            # Extract predicted eigenvectors
            predicted_ev = output[:, :, -k_feat:].cpu().numpy()
            # Normalize predicted embedding
            predicted_ev = predicted_ev / (np.linalg.norm(predicted_ev, axis=1, keepdims=True) + 1e-10)
            embedding = torch.tensor(predicted_ev, device=device)
    
    # Convert labels_test to tensor
    labels = torch.tensor(labels_test, device=device).unsqueeze(0)
    
    # Test with different context sizes
    acc_results = {}
    
    for context_size in context_sizes:
        # Ensure context_size is valid
        n_labeled = n_samples  # We use all nodes for testing
        if context_size >= n_labeled:
            continue
            
        # Generate labeled indices (all nodes)
        labeled_indices = torch.arange(n_samples, device=device).unsqueeze(0)
        
        # Generate context indices
        context_indices = torch.randperm(n_labeled, device=device)[:context_size].unsqueeze(0)
        
        # Create mask for query indices
        mask = torch.zeros(1, n_labeled, dtype=torch.bool, device=device)
        mask[0, context_indices[0]] = True
        all_indices = torch.arange(n_labeled, device=device).unsqueeze(0)
        query_indices = all_indices[~mask].view(1, -1)
        
        # Run inference with the model
        icl_model.eval()
        with torch.no_grad():
            total_loss, contextual_loss, query_loss, query_accuracy, query_pred_labels = icl_model.train_step(
                embedding, labels, labeled_indices, context_indices, query_indices
            )
        
        # Store accuracy result
        acc_results[context_size] = query_accuracy.item()
        
        print(f"Context size: {context_size}, Accuracy: {query_accuracy.item():.4f}")
    
    return acc_results, embedding[0].cpu().numpy(), xyz_test, labels_test


def compare_classifiers(icl_model, pe_model, n_samples, scale_rbf, k_nn, k_feat, test_seed,
                       percents=None, use_exact_ev=False, device=None, cache_dir=None, 
                       num_runs=25, logistic_epochs=1000, logistic_lr=0.1,
                       rkhs_epochs=500, rkhs_lr=0.05, rkhs_gamma=1.0):
    """
    Compare ICL model with logistic regression and RKHS classifier on different percentages of labeled data.
    
    Args:
        icl_model: Trained ICL model
        pe_model: PE transformer model (if use_exact_ev=False)
        n_samples: Number of nodes per graph
        scale_rbf: Scale parameter for RBF kernel
        k_nn: Number of nearest neighbors
        k_feat: Number of eigenvector features
        test_seed: Seed for test data generation
        percents: List of percentages of labeled data
        use_exact_ev: Whether to use exact eigenvectors
        device: Device for computations
        cache_dir: Directory to cache test data
        num_runs: Number of runs for averaging results
        logistic_epochs: Number of epochs for logistic regression
        logistic_lr: Learning rate for logistic regression
        rkhs_epochs: Number of epochs for RKHS classifier
        rkhs_lr: Learning rate for RKHS classifier
        rkhs_gamma: Initial gamma for RKHS classifier
        
    Returns:
        percents: List of percentages of labeled data
        averages_icl: List of ICL accuracies
        averages_log_reg: List of logistic regression accuracies
        averages_rkhs: List of RKHS classifier accuracies
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Default percentages if not provided
    if percents is None:
        percents = [3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 41, 44, 47, 50]
    
    # Get or compute test data
    if cache_dir is not None:
        L_test, xyz_test, labels_test, adjacency_test = cache_or_compute_test_data(
            n_samples=n_samples,
            scale_rbf=scale_rbf,
            k_nn=k_nn,
            test_seed=test_seed,
            cache_dir=cache_dir,
            device=device
        )
    else:
        L_test, xyz_test, labels_test, adjacency_test = generate_small_swiss_roll_in_3d(
            n_samples=n_samples,
            scale_rbf=scale_rbf,
            k_nn=k_nn,
            seed=test_seed,
            device=device
        )
    
    # Compute eigenvectors
    _, eigenvecs_torch = torch.linalg.eigh(L_test)
    eigenvecs = eigenvecs_torch.cpu().numpy()
    
    # Get embedding (either exact eigenvectors or predicted by PE model)
    if use_exact_ev:
        # Select and normalize eigenvectors
        eigenvecs_selected = eigenvecs[:, :k_feat]
        embedding = eigenvecs_selected / (np.linalg.norm(eigenvecs_selected, axis=1, keepdims=True) + 1e-10)
    else:
        # Create Z tensor for PE model input
        Z = torch.zeros([1, n_samples, 2*n_samples + k_feat], device=device)
        for row_idx in range(n_samples):
            Z[0, row_idx, 0:3] = torch.tensor(xyz_test[row_idx, :], device=device)
            Z[0, row_idx, n_samples:2*n_samples] = L_test[row_idx, :]
            Z[0, row_idx, 2*n_samples:] = 0.0  # Zero out eigenvectors
        
        # Zero out Laplacian and additional features from input
        Z_in = Z.clone()
        Z_in[:, :, n_samples:2*n_samples] = 0.0
        Z_in[:, :, 2*n_samples:] = 0.0
        
        # Predict with PE model
        pe_model.eval()
        with torch.no_grad():
            Z_out = pe_model(Z_in)
            predicted_ev = Z_out[0, :, -k_feat:].cpu().numpy()
            embedding = predicted_ev / (np.linalg.norm(predicted_ev, axis=1, keepdims=True) + 1e-10)
    
    # Convert embedding to tensor
    X_embedding = torch.tensor(embedding, dtype=torch.float32)
    
    # Convert labels to tensor
    labels_tensor = torch.tensor(labels_test, dtype=torch.float32)
    
    # Results storage
    averages_icl = []
    averages_log_reg = []
    averages_rkhs = []
    
    for percent in percents:
        acc_icl_runs = []
        acc_log_reg_runs = []
        acc_rkhs_runs = []
        
        n_labeled = int(n_samples * percent / 100)
        if n_labeled <= 1:  # Skip if too few labeled nodes
            continue
            
        for run in range(num_runs):
            # Randomly select labeled indices
            indices = np.arange(n_samples)
            np.random.shuffle(indices)
            labeled_indices = indices[:n_labeled]
            unlabeled_indices = indices[n_labeled:]
            
            # Prepare data for classifiers
            X_train = X_embedding[labeled_indices]
            y_train = labels_tensor[labeled_indices]
            X_test = X_embedding[unlabeled_indices]
            y_test = labels_tensor[unlabeled_indices]
            
            # Train logistic regression
            acc_log_reg = train_logistic_regression(
                X_train, y_train, X_test, y_test, 
                epochs=logistic_epochs, lr=logistic_lr
            )
            acc_log_reg_runs.append(acc_log_reg)
            
            # Train RKHS classifier
            acc_rkhs = train_rkhs_classifier(
                X_train, y_train, X_test, y_test,
                gamma=rkhs_gamma, epochs=rkhs_epochs, lr=rkhs_lr
            )
            acc_rkhs_runs.append(acc_rkhs)
            
            # Test ICL model
            icl_model.eval()
            with torch.no_grad():
                embedding_tensor = torch.tensor(embedding, device=device).unsqueeze(0)
                labels_all = torch.tensor(labels_test, device=device).unsqueeze(0)
                all_indices = torch.arange(n_samples, device=device).unsqueeze(0)
                
                context_indices = torch.tensor(labeled_indices, device=device).unsqueeze(0)
                query_indices = torch.tensor(unlabeled_indices, device=device).unsqueeze(0)
                
                _, _, _, query_accuracy, _ = icl_model.train_step(
                    embedding_tensor, 
                    labels_all, 
                    all_indices,
                    context_indices, 
                    query_indices
                )
                
                acc_icl = query_accuracy.item()
                acc_icl_runs.append(acc_icl)
        
        # Compute averages
        avg_icl = np.mean(acc_icl_runs)
        avg_log_reg = np.mean(acc_log_reg_runs)
        avg_rkhs = np.mean(acc_rkhs_runs)
        
        averages_icl.append(avg_icl)
        averages_log_reg.append(avg_log_reg)
        averages_rkhs.append(avg_rkhs)
        
        print(f"Percent labeled: {percent}%")
        print(f"  ICL accuracy (avg of {num_runs} runs): {avg_icl:.4f}")
        print(f"  LogReg accuracy (avg of {num_runs} runs): {avg_log_reg:.4f}")
        print(f"  RKHS accuracy (avg of {num_runs} runs): {avg_rkhs:.4f}")
    
    return percents, averages_icl, averages_log_reg, averages_rkhs


def plot_accuracy_vs_context(acc_results, title="Accuracy vs Context Size", save_path=None):
    """
    Plot accuracy vs context size.
    
    Args:
        acc_results: Dictionary mapping context size to accuracy
        title: Plot title
        save_path: Path to save the figure
    """
    context_sizes = sorted(acc_results.keys())
    accuracies = [acc_results[size] for size in context_sizes]
    
    plt.figure(figsize=(10, 6))
    plt.plot(context_sizes, accuracies, 'o-', linewidth=2)
    plt.xlabel('Context Size')
    plt.ylabel('Accuracy')
    plt.title(title)
    plt.grid(True)
    
    # Add percentage on each point
    for x, y in zip(context_sizes, accuracies):
        plt.annotate(f"{y:.3f}", (x, y), textcoords="offset points", 
                    xytext=(0, 10), ha='center')
    
    if save_path:
        plt.savefig(save_path)
        print(f"Plot saved to {save_path}")
    
    plt.show()


def plot_embedding_comparison(real_embedding, pred_embedding, title="Embedding Comparison", save_path=None):
    """
    Plot comparison between real and predicted embeddings.
    
    Args:
        real_embedding: Real embedding array
        pred_embedding: Predicted embedding array
        title: Plot title
        save_path: Path to save the figure
    """
    # Number of eigenvectors to compare
    n_evecs = min(real_embedding.shape[1], pred_embedding.shape[1], 4)
    
    fig, axs = plt.subplots(n_evecs, 1, figsize=(10, 3*n_evecs))
    if n_evecs == 1:
        axs = [axs]
    
    for i in range(n_evecs):
        # Handle sign ambiguity
        corr_pos = np.corrcoef(real_embedding[:, i], pred_embedding[:, i])[0, 1]
        corr_neg = np.corrcoef(real_embedding[:, i], -pred_embedding[:, i])[0, 1]
        
        vec_to_plot = -pred_embedding[:, i] if abs(corr_neg) > abs(corr_pos) else pred_embedding[:, i]
        corr = max(abs(corr_pos), abs(corr_neg))
        
        axs[i].plot(real_embedding[:, i], 'b-', linewidth=2, label='Real')
        axs[i].plot(vec_to_plot, 'r--', linewidth=2, label='Predicted')
        axs[i].set_title(f"Embedding dimension {i+1} (Correlation: {corr:.4f})")
        axs[i].grid(True)
        axs[i].legend()
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust for suptitle
    
    if save_path:
        plt.savefig(save_path)
        print(f"Embedding comparison plot saved to {save_path}")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Train In-Context Learning (ICL) Model")
    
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
    
    # ICL model parameters
    parser.add_argument("--n_layer", type=int, default=ICL_MODEL_CONFIG["n_layer"], 
                        help="Number of transformer layers")
    parser.add_argument("--kernel", type=str, default=ICL_MODEL_CONFIG["kernel"], 
                        choices=["linear", "rbf", "exp", "softmax"],
                        help="Kernel type for ICL")
    parser.add_argument("--lr", type=float, default=ICL_MODEL_CONFIG["lr"], 
                        help="Learning rate")
    parser.add_argument("--max_iters", type=int, default=ICL_MODEL_CONFIG["max_iters"], 
                        help="Number of training iterations")
    parser.add_argument("--label_percent", type=int, default=ICL_MODEL_CONFIG["label_percent"], 
                        help="Percentage of labeled nodes")
    parser.add_argument("--context_size", type=int, default=ICL_MODEL_CONFIG["context_size"], 
                        help="Number of context nodes")
    parser.add_argument("--k_feat", type=int, default=PE_MODEL_CONFIG["k_feat"], 
                        help="Number of eigenvector features")
    
    # PE model options
    parser.add_argument("--use_exact_ev", action="store_true", 
                        help="Use exact eigenvectors instead of predicted ones")
    parser.add_argument("--pe_model_path", type=str, default=MODEL_PATHS["pe_model"], 
                        help="Path to the PE model (if not using exact eigenvectors)")
    
    # Classifier comparison parameters
    parser.add_argument("--num_runs", type=int, default=EVAL_CONFIG["num_runs"], 
                        help="Number of runs for averaging results")
    parser.add_argument("--logistic_epochs", type=int, default=EVAL_CONFIG["logistic_epochs"], 
                        help="Number of epochs for logistic regression")
    parser.add_argument("--logistic_lr", type=float, default=EVAL_CONFIG["logistic_lr"], 
                        help="Learning rate for logistic regression")
    parser.add_argument("--rkhs_epochs", type=int, default=EVAL_CONFIG["rkhs_epochs"], 
                        help="Number of epochs for RKHS classifier")
    parser.add_argument("--rkhs_lr", type=float, default=EVAL_CONFIG["rkhs_lr"], 
                        help="Learning rate for RKHS classifier")
    parser.add_argument("--rkhs_gamma", type=float, default=EVAL_CONFIG["rkhs_gamma"],
                        help="Initial gamma for RKHS classifier")
    
    # File paths
    parser.add_argument("--model_path", type=str, 
                        default=None, 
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
    parser.add_argument("--compare_classifiers", action="store_true", 
                        help="Compare ICL with logistic regression and RKHS")
    
    args = parser.parse_args()
    
    # Set default model path based on whether we're using exact eigenvectors
    if args.model_path is None:
        args.model_path = MODEL_PATHS["icl_model_exact"] if args.use_exact_ev else MODEL_PATHS["icl_model_predicted"]
    
    # Create directories if they don't exist
    os.makedirs(os.path.dirname(args.model_path), exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.figure_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    
    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Set up logger
    ev_type = "exact" if args.use_exact_ev else "predicted"
    experiment_name = f"icl_model_{ev_type}_n{args.n_samples}_k{args.k_nn}_context{args.context_size}_kernel{args.kernel}"
    logger = TrainingLogger(
        log_dir=args.log_dir,
        experiment_name=experiment_name,
        config=vars(args)
    )
    
    # Load PE model if not using exact eigenvectors
    pe_model = None
    if not args.use_exact_ev:
        if os.path.exists(args.pe_model_path):
            print(f"Loading PE model from {args.pe_model_path}")
            pe_model = Transformer_E(
                PE_MODEL_CONFIG["n_layer"], 
                PE_MODEL_CONFIG["n_head"], 
                n=args.n_samples, 
                d=args.n_samples, 
                k=args.k_feat, 
                var=PE_MODEL_CONFIG["var"],
                device=device
            )
            pe_model.load_model(args.pe_model_path, map_location=device)
        else:
            raise FileNotFoundError(f"PE model not found at {args.pe_model_path}. Please train a PE model first.")
    
    # Either load or train the ICL model
    if args.load_model and os.path.exists(args.model_path):
        print(f"Loading ICL model from {args.model_path}")
        icl_model = InContextClassifier(
            n_layers=args.n_layer, 
            n_categories=2, 
            kernel=args.kernel, 
            pe_dim=args.k_feat,
            device=device
        )
        icl_model.load_model(args.model_path, map_location=device)
    else:
        print(f"Training ICL model with {args.kernel} kernel and {'exact' if args.use_exact_ev else 'predicted'} eigenvectors...")
        icl_model, losses, accuracies = train_icl_fixed_pe(
            batch_size=args.batch_size,
            n_samples=args.n_samples,
            k_values=args.k_nn,
            n_layer=args.n_layer,
            lr=args.lr,
            max_iters=args.max_iters,
            k_feat=args.k_feat,
            label_percent=args.label_percent,
            context_size=args.context_size,
            kernel=args.kernel,
            use_exact_ev=args.use_exact_ev,
            pe_model=pe_model,
            save_path=args.model_path,
            seed=args.seed,
            logger=logger,
            device=device
        )
        
        # Plot training losses and accuracies
        if not args.skip_plot:
            plt.figure(figsize=(12, 5))
            
            plt.subplot(1, 2, 1)
            plt.plot(losses)
            plt.xlabel('Iteration')
            plt.ylabel('Loss')
            plt.title('ICL Training Loss')
            
            plt.subplot(1, 2, 2)
            plt.plot(accuracies)
            plt.xlabel('Iteration')
            plt.ylabel('Accuracy')
            plt.title('ICL Training Accuracy')
            
            plt.tight_layout()
            loss_acc_fig_path = os.path.join(args.figure_dir, f"{experiment_name}_training.png")
            plt.savefig(loss_acc_fig_path)
            plt.close()
    
    # Testing phase
    if not args.skip_test:
        print(f"\nTesting ICL model on a new Swiss roll (seed={args.test_seed})...")
        
        # Test with varying context sizes
        context_sizes = [1, 2, 3, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90]
        context_sizes = [c for c in context_sizes if c < args.n_samples]
        
        acc_results, test_embedding, xyz_test, labels_test = test_icl_model(
            icl_model=icl_model,
            pe_model=pe_model,
            n_samples=args.n_samples,
            scale_rbf=args.scale_rbf,
            k_nn=args.k_nn,
            k_feat=args.k_feat,
            test_seed=args.test_seed,
            context_sizes=context_sizes,
            use_exact_ev=args.use_exact_ev,
            device=device,
            cache_dir=args.cache_dir
        )
        
        # Plot test results
        if not args.skip_plot:
            # Plot accuracy vs context size
            context_fig_path = os.path.join(args.figure_dir, f"{experiment_name}_context_accuracy.png")
            plot_accuracy_vs_context(
                acc_results,
                title=f"ICL Accuracy vs Context Size ({args.kernel} kernel, {'exact' if args.use_exact_ev else 'predicted'} eigenvectors)",
                save_path=context_fig_path
            )
            
            # Plot the 3D Swiss roll test data with embedding coloring
            from utils.plot import plot_swiss_roll_colored_by_embedding
            swiss_roll_fig_path = os.path.join(args.figure_dir, f"{experiment_name}_swiss_roll_embedding.png")
            plot_swiss_roll_3d(
                xyz_test, 
                labels_test,
                title=f"Swiss Roll Colored by {'Exact' if args.use_exact_ev else 'Predicted'} Embedding",
                save_path=swiss_roll_fig_path
            )
    
    # Compare ICL with logistic regression and RKHS
    if args.compare_classifiers:
        print("\nComparing ICL with logistic regression and RKHS classifier...")
        percents, averages_icl, averages_log_reg, averages_rkhs = compare_classifiers(
            icl_model=icl_model,
            pe_model=pe_model,
            n_samples=args.n_samples,
            scale_rbf=args.scale_rbf,
            k_nn=args.k_nn,
            k_feat=args.k_feat,
            test_seed=args.test_seed,
            percents=EVAL_CONFIG["percents"],
            use_exact_ev=args.use_exact_ev,
            device=device,
            cache_dir=args.cache_dir,
            num_runs=args.num_runs,
            logistic_epochs=args.logistic_epochs,
            logistic_lr=args.logistic_lr,
            rkhs_epochs=args.rkhs_epochs,
            rkhs_lr=args.rkhs_lr,
            rkhs_gamma=args.rkhs_gamma
        )
        
        # Plot comparison results
        if not args.skip_plot:
            plt.figure(figsize=(14, 8))
            plt.plot(percents, averages_icl, marker='o', linewidth=2, markersize=8, label=f'ICL with {args.kernel} kernel')
            plt.plot(percents, averages_log_reg, marker='s', linewidth=2, markersize=8, label='Logistic Regression')
            plt.plot(percents, averages_rkhs, marker='^', linewidth=2, markersize=8, label='RKHS Classifier')
            plt.xlabel('Percent Labeled', fontsize=14)
            plt.ylabel('Accuracy', fontsize=14)
            plt.title(f'Classifier Performance with {"Exact" if args.use_exact_ev else "Predicted"} Eigenvectors ({args.num_runs} Run Average)', fontsize=16)
            plt.legend(fontsize=12)
            plt.grid(True)
            plt.xticks(percents)
            plt.ylim(0, 1)
            
            compare_fig_path = os.path.join(args.figure_dir, f"{experiment_name}_classifier_comparison.png")
            plt.savefig(compare_fig_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            # Save results to file
            results_data = {
                'percents': percents,
                'icl_accuracy': averages_icl,
                'logreg_accuracy': averages_log_reg,
                'rkhs_accuracy': averages_rkhs
            }
            import json
            results_path = os.path.join(args.log_dir, f"{experiment_name}_classifier_results.json")
            with open(results_path, 'w') as f:
                json.dump(results_data, f, indent=2)
    
    print("Done!")


if __name__ == "__main__":
    main()