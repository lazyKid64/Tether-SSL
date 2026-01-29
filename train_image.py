#!/usr/bin/env python
# coding: utf-8

# In[1]:

# Cell 1: Import Libraries and Define Helper Functions
import re
import torch
from torch import nn
from matplotlib import pyplot as plt
import numpy as np
import os
from sklearn.datasets import make_swiss_roll
from sklearn.neighbors import kneighbors_graph
import networkx as nx
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import shutil

import os
import sys
import argparse
import torch
import numpy as np
import copy
import datetime
import matplotlib.pyplot as plt
from torch.optim import AdamW

from models.joint_model_image_modified import EndToEndLapPEICLTransformer,LogisticRegressionClassifier,RKHSClassifier
from models.transformer_rbf import Transformer_RBF
from models.transformer_e import Transformer_E
from models.icl import InContextClassifier
from data.swiss_roll import get_or_generate_data,generate_small_swiss_roll_in_3d, cache_or_compute_test_data
from data.Sphere import get_or_generate_data_sphere,generate_in_context_sphere_graphs
from data.cylinder import get_or_generate_data_cylinder
from data.FlatTorus import get_or_generate_data_torus
from data.cone import get_or_generate_data_cone
from data.product_manifold import get_or_generate_data_product
from data.image_data_scale import get_or_generate_data_image
# get_or_generate_data_cone
from utils.training import TrainingLogger, train_logistic_regression, train_rkhs_classifier,train_vectorized_logistic_regression,train_vectorized_rkhs_classifier
from utils.plot import plot_multiple_losses, plot_multiple_accuracies
from train_lap import train_transformer_to_predict_laplacian
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from config.default_config import DATA_CONFIG, LAP_MODEL_CONFIG, PE_MODEL_CONFIG, ICL_MODEL_CONFIG
from config.default_config import END_TO_END_CONFIG, MODEL_PATHS, RESULTS_PATHS, TEST_MODES, EVAL_CONFIG
from utils.plot import plot_individual_accuracies,plot_test_results

from models.small_transformer_model import SmallScaleTransformer, create_small_transformer

import random

torch.set_printoptions(precision=2, linewidth=160)

# Cell 4: Training Function to Predict the Laplacian using the RBF–activated Transformer

os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
# # In[ ]:
from tqdm import tqdm

n_samples = 100
batch_size = 750
scale_rbf = 10
k_nn = 10
seed = 1
n_layer = 1
n_head = 1
var = 0.1
lr = 0.0005
max_iters = 1
stride = 10
clip_r = 1.0
k_feat = 4  # Set k_feat here
n_nodes = n_samples

import torch.nn.functional as F
    
# Train the ICL Transformer with Embeddings from a PE Transformer with Fixed Weights.


# Ensure GPU usage if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.cuda.empty_cache()

def get_or_generate(epoch, batch_size, n_samples, scale_rbf, k_nn, device, label_percent, context_size, k_feat, data_dir="./cached_data", force=False, data_type='swiss_roll', add_noises=0.0, args=None):
    """
    Get or generate data based on data_type.
    Now includes enhanced support for ImageNet, CIFAR, and augmented image data.
    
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
        data_type: Type of data to generate ('swiss_roll', 'sphere', 'combine', 'combine-5', 'image_data', etc.)
        add_noises: Scale factor for additional Gaussian noise (default: 0.0)
        args: Command line arguments object containing geometry-specific parameters
        
    Returns:
        Tuple of all data tensors and indices
    """
    if n_samples == 100 and context_size == 40 and label_percent == 50:
        data_dir = DATA_CONFIG['data_cache_dir']
        if batch_size != 450:
            data_dir = data_dir + '/' + str(batch_size)
    else:
        data_dir = data_dir + '/' + str(n_samples) + '_' + str(label_percent) + '_' + str(context_size)
        if batch_size != 450:
            data_dir = data_dir + '/' + 'batch_size_' + str(batch_size)
    
    if hasattr(args, 'add_seed_suffix_data') and args.add_seed_suffix_data is not False:
        data_dir = data_dir + f"_add_seed_suffix_data_{args.seed:.4f}"
    
    if hasattr(args, 'geo_distances_thresshold') and args.geo_distances_thresshold is not None:
        data_dir = data_dir + f"_geo_distances_thresshold_{args.geo_distances_thresshold:.4f}"
    # import pdb
    # pdb.set_trace()
    # Add dataset-specific suffixes to data_dir for image data
    if data_type == 'image_data' or (data_type == 'combine_manifold' and args.manifold_list and 'image_data' in args.manifold_list.split(',')):
        dataset_type = getattr(args, 'dataset_type', 'folder')
        if dataset_type != 'folder':
            data_dir = data_dir + f"_dataset_{dataset_type}"
        
        if getattr(args, 'use_vgg_features', False):
            data_dir = data_dir + "_vgg_features"
        
        if getattr(args, 'image_noise_level', 0.0) > 0:
            data_dir = data_dir + f"_img_noise_{args.image_noise_level}_{getattr(args, 'image_aug_type', 'pixel')}"
        
        if getattr(args, 'embedding_noise_level', 0.0) > 0:
            data_dir = data_dir + f"_emb_noise_{args.embedding_noise_level}"

    if args.manifold_list:
        manifold_list = args.manifold_list.split(',')
    else:
        print("Warning: No manifold list provided. Using default ['swiss_roll', 'sphere'].")
        manifold_list = ['swiss_roll', 'sphere']
    
    # Get thresholds and target ratios if provided
    manifold_thresholds = {}
    manifold_target_ratios = {}
    
    if hasattr(args, 'manifold_list_threshold') and args.manifold_list_threshold:
        threshold_values = args.manifold_list_threshold.split(',')
        if len(threshold_values) == len(manifold_list):
            for i, manifold in enumerate(manifold_list):
                try:
                    manifold_thresholds[manifold] = float(threshold_values[i])
                except ValueError:
                    print(f"Warning: Invalid threshold value for {manifold}. Using default.")
                    manifold_thresholds[manifold] = args.prod_threshold if hasattr(args, 'prod_threshold') else 0.5
        else:
            print(f"Warning: Number of threshold values ({len(threshold_values)}) doesn't match number of manifolds ({len(manifold_list)}).")
            for manifold in manifold_list:
                manifold_thresholds[manifold] = args.prod_threshold if hasattr(args, 'prod_threshold') else 0.5
    else:
        for manifold in manifold_list:
            manifold_thresholds[manifold] = args.prod_threshold if hasattr(args, 'prod_threshold') else 0.5
    
    if hasattr(args, 'manifold_list_target_ratio') and args.manifold_list_target_ratio:
        ratio_values = args.manifold_list_target_ratio.split(',')
        if len(ratio_values) == len(manifold_list):
            for i, manifold in enumerate(manifold_list):
                try:
                    manifold_target_ratios[manifold] = float(ratio_values[i])
                except ValueError:
                    print(f"Warning: Invalid target ratio value for {manifold}. Using default.")
                    manifold_target_ratios[manifold] = args.target_ratio if hasattr(args, 'target_ratio') else None
        else:
            print(f"Warning: Number of target ratio values ({len(ratio_values)}) doesn't match number of manifolds ({len(manifold_list)}).")
            for manifold in manifold_list:
                manifold_target_ratios[manifold] = args.target_ratio if hasattr(args, 'target_ratio') else None
    else:
        for manifold in manifold_list:
            manifold_target_ratios[manifold] = args.target_ratio if hasattr(args, 'target_ratio') else None

    # Handle different data types
    if data_type == 'sphere':
        single_manifold_list = [data_type]
        
        # Set up custom args for this manifold
        manifold_args = copy.deepcopy(args)
        manifold_args.prod_threshold = manifold_thresholds[data_type]
        manifold_args.target_ratio = manifold_target_ratios[data_type]
        
        raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev = get_or_generate_data_product(
            manifold_list=single_manifold_list,
            epoch=epoch,
            batch_size=batch_size,
            n_samples=n_samples,
            scale_rbf=scale_rbf,
            k_nn=k_nn,
            device=device,
            label_percent=label_percent,
            context_size=context_size,
            k_feat=k_feat,
            data_dir=data_dir,
            force=force,
            args=manifold_args,
        )
    elif data_type == 'swiss_roll':
        single_manifold_list = [data_type]
        
        # Set up custom args for this manifold
        manifold_args = copy.deepcopy(args)
        manifold_args.prod_threshold = manifold_thresholds[data_type]
        manifold_args.target_ratio = manifold_target_ratios[data_type]
        
        raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev = get_or_generate_data_product(
            manifold_list=single_manifold_list,
            epoch=epoch,
            batch_size=batch_size,
            n_samples=n_samples,
            scale_rbf=scale_rbf,
            k_nn=k_nn,
            device=device,
            label_percent=label_percent,
            context_size=context_size,
            k_feat=k_feat,
            data_dir=data_dir,
            force=force,
            args=manifold_args,
        )
    elif data_type == 'cylinder':
        single_manifold_list = [data_type]
        
        # Set up custom args for this manifold
        manifold_args = copy.deepcopy(args)
        manifold_args.prod_threshold = manifold_thresholds[data_type]
        manifold_args.target_ratio = manifold_target_ratios[data_type]
        
        raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev = get_or_generate_data_product(
            manifold_list=single_manifold_list,
            epoch=epoch,
            batch_size=batch_size,
            n_samples=n_samples,
            scale_rbf=scale_rbf,
            k_nn=k_nn,
            device=device,
            label_percent=label_percent,
            context_size=context_size,
            k_feat=k_feat,
            data_dir=data_dir,
            force=force,
            args=manifold_args,
        )
    elif data_type == 'torus':
        single_manifold_list = [data_type]
        
        # Set up custom args for this manifold
        manifold_args = copy.deepcopy(args)
        manifold_args.prod_threshold = manifold_thresholds[data_type]
        manifold_args.target_ratio = manifold_target_ratios[data_type]
        
        raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev = get_or_generate_data_product(
            manifold_list=single_manifold_list,
            epoch=epoch,
            batch_size=batch_size,
            n_samples=n_samples,
            scale_rbf=scale_rbf,
            k_nn=k_nn,
            device=device,
            label_percent=label_percent,
            context_size=context_size,
            k_feat=k_feat,
            data_dir=data_dir,
            force=force,
            args=manifold_args,
        )
    elif data_type == 'cone':
        single_manifold_list = [data_type]
        
        # Set up custom args for this manifold
        manifold_args = copy.deepcopy(args)
        manifold_args.prod_threshold = manifold_thresholds[data_type]
        manifold_args.target_ratio = manifold_target_ratios[data_type]
        
        raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev = get_or_generate_data_product(
            manifold_list=single_manifold_list,
            epoch=epoch,
            batch_size=batch_size,
            n_samples=n_samples,
            scale_rbf=scale_rbf,
            k_nn=k_nn,
            device=device,
            label_percent=label_percent,
            context_size=context_size,
            k_feat=k_feat,
            data_dir=data_dir,
            force=force,
            args=manifold_args,
        )
    elif data_type == 'product_manifold':
        if args.manifold_list:
            manifold_list = args.manifold_list.split(',')

        raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev = get_or_generate_data_product(
            manifold_list=manifold_list,
            epoch=epoch,
            batch_size=batch_size,
            n_samples=n_samples,
            scale_rbf=scale_rbf,
            k_nn=k_nn,
            device=device,
            label_percent=label_percent,
            context_size=context_size,
            k_feat=k_feat,
            data_dir=data_dir,
            force=force,
            args=args,
        )
    elif data_type == 'image_data':
        # Determine the image directory/dataset path
        if hasattr(args, 'dataset_type') and args.dataset_type in ['imagenet10','imagenet100', 'cifar10', 'cifar100']:
            image_dir = getattr(args, 'dataset_path', args.image_dir)
        else:
            image_dir = args.image_dir
        
        raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev = get_or_generate_data_image(
            epoch,
            batch_size,
            n_samples,
            scale_rbf,
            k_nn,
            device,
            label_percent,
            context_size,
            k_feat,
            data_dir=data_dir,
            image_dir=image_dir,
            force=force,
            pixel_scale_factor=getattr(args, 'pixel_scale_factor', None),
            downsample_size=getattr(args, 'downsample_size', None),
            scale_factor=getattr(args, 'scale_factor', 1.0),
            args=args,
        )
        
        # Apply additional processing if needed
        if getattr(args, 'normalize_features', False):
            # Normalize features to unit norm
            raw_data = F.normalize(raw_data, p=2, dim=-1)
        
        if getattr(args, 'feature_dropout', 0.0) > 0 and epoch < 99999:  # Only during training
            # Apply dropout to features for regularization
            dropout_mask = torch.rand_like(raw_data) > args.feature_dropout
            raw_data = raw_data * dropout_mask
        
        # Visualization if requested
        if getattr(args, 'visualize_samples', False) and epoch % 10 == 0:
            try:
                visualize_image_batch(raw_data, labels_tensor, n_samples=10)
            except Exception as e:
                print(f"Warning: Could not visualize samples: {e}")
        
        # Save feature statistics if requested
        if getattr(args, 'save_feature_stats', False) and epoch % 10 == 0:
            try:
                stats = {
                    'mean': raw_data.mean().item(),
                    'std': raw_data.std().item(),
                    'min': raw_data.min().item(),
                    'max': raw_data.max().item(),
                    'feature_dim': raw_data.shape[-1]
                }
                stats_file = os.path.join(data_dir, f"feature_stats_epoch_{epoch}.json")
                import json
                os.makedirs(os.path.dirname(stats_file), exist_ok=True)
                with open(stats_file, 'w') as f:
                    json.dump(stats, f, indent=2)
                print(f"Saved feature statistics to {stats_file}")
            except Exception as e:
                print(f"Warning: Could not save feature statistics: {e}")
        
        # Add Gaussian noise if add_noises > 0 (handle early for image_data)
        if add_noises > 0:
            # Get the original shape and add 7 additional noise dimensions
            batch_size_cur, n_nodes, orig_dim = raw_data.shape
            noise_shape = (batch_size_cur, n_nodes, 7)
            
            # Generate Gaussian noise with scale controlled by add_noises parameter
            noise = torch.randn(noise_shape, device=raw_data.device) * add_noises
            
            # Concatenate the original data with the noise along the last dimension
            augmented_raw_data = torch.cat([raw_data, noise], dim=2)
            
            return augmented_raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev
        
        return raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev
        
    elif data_type == 'combine_manifold':
        if args.manifold_list:
            manifold_list = args.manifold_list.split(',')
        else:
            print("Warning: No manifold list provided. Using default ['swiss_roll', 'sphere'].")
            manifold_list = ['swiss_roll', 'sphere']
        
        # Check if 'image_data' is in manifold_list
        has_image_data = 'image_data' in manifold_list
        
        # Create cache filename based on manifold list and parameters
        cache_params = []
        for manifold in manifold_list:
            param_str = f"{manifold}_t{manifold_thresholds[manifold]:.4f}"
            if manifold_target_ratios[manifold] is not None:
                param_str += f"_r{manifold_target_ratios[manifold]:.4f}"
            
            # Add image data specific parameters to cache key
            if manifold == 'image_data':
                dataset_type = getattr(args, 'dataset_type', 'folder')
                if dataset_type != 'folder':
                    param_str += f"_dataset{dataset_type}"
                
                if getattr(args, 'use_vgg_features', False):
                    param_str += "_vgg"
                
                if getattr(args, 'image_noise_level', 0.0) > 0:
                    param_str += f"_imgnoise{args.image_noise_level}_{getattr(args, 'image_aug_type', 'pixel')}"
                
                if getattr(args, 'embedding_noise_level', 0.0) > 0:
                    param_str += f"_embnoise{args.embedding_noise_level}"
                
                if getattr(args, 'normalize_features', False):
                    param_str += "_norm"
                
                if getattr(args, 'feature_dropout', 0.0) > 0:
                    param_str += f"_dropout{args.feature_dropout}"
                param_str += f"scale_rbf{args.scale_rbf}"
                param_str += f"vgg_level{args.vgg_level}"
            cache_params.append(param_str)
        
        cache_file = os.path.join(data_dir, f"combined_manifold_{'_'.join(cache_params)}_epoch_{epoch}.pt")
        
        success = False

        if (not force) and os.path.exists(cache_file):
            try:
                # print(cache_file)
                # print(f"Loading cached combined manifold data for epoch {epoch}...")
                cached_data = torch.load(cache_file)
                raw_data = cached_data['raw_data']
                real_lap = cached_data['real_lap']
                labels_tensor = cached_data['labels_tensor']
                real_adj = cached_data['real_adj']
                labeled_indices = cached_data['labeled_indices']
                context_indices = cached_data['context_indices']
                query_indices = cached_data['query_indices']
                real_ev = cached_data['real_ev']
                success = True
            except:
                success = False
        
        if not success:
            print(f"Generating new combined manifold data for epoch {epoch}...")
            
            # Generate data for each manifold in the list
            all_manifold_data = {}
            for manifold_type in manifold_list:
                # Set up custom args for this manifold
                manifold_args = copy.deepcopy(args)
                manifold_args.prod_threshold = manifold_thresholds[manifold_type]
                manifold_args.target_ratio = manifold_target_ratios[manifold_type]
                
                # Check if we need to handle image data specifically
                if manifold_type == 'image_data':
                    # Determine the image directory/dataset path
                    if hasattr(manifold_args, 'dataset_type') and manifold_args.dataset_type in ['imagenet10', 'imagenet100', 'cifar10', 'cifar100']:
                        image_dir = getattr(manifold_args, 'dataset_path', getattr(manifold_args, 'image_dir', args.image_dir))
                    else:
                        image_dir = getattr(manifold_args, 'image_dir', args.image_dir)
                    
                    data, lap, labels, adj, labeled_idx, context_idx, query_idx, ev = get_or_generate_data_image(
                        epoch,
                        batch_size,
                        n_samples,
                        scale_rbf,
                        k_nn,
                        device,
                        label_percent,
                        context_size,
                        k_feat,
                        data_dir=data_dir,
                        image_dir=image_dir,
                        force=force,
                        pixel_scale_factor=getattr(manifold_args, 'pixel_scale_factor', None),
                        downsample_size=getattr(manifold_args, 'downsample_size', None),
                        scale_factor=getattr(manifold_args, 'scale_factor', 1.0),
                        args=manifold_args,
                    )
                    
                    # Apply additional processing if needed for image data in combined manifolds
                    if getattr(manifold_args, 'normalize_features', False):
                        # Normalize features to unit norm
                        data = F.normalize(data, p=2, dim=-1)
                    
                    if getattr(manifold_args, 'feature_dropout', 0.0) > 0 and epoch < 99999:  # Only during training
                        # Apply dropout to features for regularization
                        dropout_mask = torch.rand_like(data) > manifold_args.feature_dropout
                        data = data * dropout_mask
                else:
                    # For non-image manifolds, use product manifold generation
                    single_manifold_list = [manifold_type]
                    data, lap, labels, adj, labeled_idx, context_idx, query_idx, ev = get_or_generate_data_product(
                        manifold_list=single_manifold_list,
                        epoch=epoch,
                        batch_size=batch_size,
                        n_samples=n_samples,
                        scale_rbf=scale_rbf,
                        k_nn=k_nn,
                        device=device,
                        label_percent=label_percent,
                        context_size=context_size,
                        k_feat=k_feat,
                        data_dir=data_dir,
                        force=force,
                        args=manifold_args,
                    )
                
                all_manifold_data[manifold_type] = {
                    'data': data, 'lap': lap, 'labels': labels, 'adj': adj,
                    'labeled_idx': labeled_idx, 'context_idx': context_idx,
                    'query_idx': query_idx, 'ev': ev
                }

            # Calculate samples per manifold
            n_manifolds = len(manifold_list)
            samples_per_manifold = batch_size // n_manifolds
            remainder = batch_size % n_manifolds
            
            # Distribute samples across manifolds
            manifold_batch_sizes = [samples_per_manifold] * n_manifolds
            for i in range(remainder):
                manifold_batch_sizes[i] += 1
            
            # Combine data from all manifolds
            raw_data_parts = []
            real_lap_parts = []
            labels_tensor_parts = []
            real_adj_parts = []
            labeled_indices_parts = []
            context_indices_parts = []
            query_indices_parts = []
            real_ev_parts = []
            
            for i, manifold_type in enumerate(manifold_list):
                m_data = all_manifold_data[manifold_type]
                batch_size_for_manifold = manifold_batch_sizes[i]
                
                raw_data_parts.append(m_data['data'][:batch_size_for_manifold])
                real_lap_parts.append(m_data['lap'][:batch_size_for_manifold])
                labels_tensor_parts.append(m_data['labels'][:batch_size_for_manifold])
                real_adj_parts.append(m_data['adj'][:batch_size_for_manifold])
                labeled_indices_parts.append(m_data['labeled_idx'][:batch_size_for_manifold])
                context_indices_parts.append(m_data['context_idx'][:batch_size_for_manifold])
                query_indices_parts.append(m_data['query_idx'][:batch_size_for_manifold])
                real_ev_parts.append(m_data['ev'][:batch_size_for_manifold])
            
            # Concatenate all parts
            raw_data = torch.cat(raw_data_parts, dim=0)
            real_lap = torch.cat(real_lap_parts, dim=0)
            labels_tensor = torch.cat(labels_tensor_parts, dim=0)
            real_adj = torch.cat(real_adj_parts, dim=0)
            labeled_indices = torch.cat(labeled_indices_parts, dim=0)
            context_indices = torch.cat(context_indices_parts, dim=0)
            query_indices = torch.cat(query_indices_parts, dim=0)
            real_ev = torch.cat(real_ev_parts, dim=0)
            
            # Apply combined visualization and stats for image data if present
            if has_image_data:
                # Visualization if requested
                if getattr(args, 'visualize_samples', False) and epoch % 10 == 0:
                    try:
                        # Find which parts of the batch contain image data
                        image_start_idx = 0
                        for i, manifold_type in enumerate(manifold_list):
                            if manifold_type == 'image_data':
                                image_end_idx = image_start_idx + manifold_batch_sizes[i]
                                visualize_image_batch(raw_data[image_start_idx:image_end_idx], 
                                                    labels_tensor[image_start_idx:image_end_idx], n_samples=5)
                                break
                            image_start_idx += manifold_batch_sizes[i]
                    except Exception as e:
                        print(f"Warning: Could not visualize combined manifold samples: {e}")
                
                # Save feature statistics if requested
                if getattr(args, 'save_feature_stats', False) and epoch % 10 == 0:
                    try:
                        stats = {
                            'mean': raw_data.mean().item(),
                            'std': raw_data.std().item(),
                            'min': raw_data.min().item(),
                            'max': raw_data.max().item(),
                            'feature_dim': raw_data.shape[-1],
                            'manifold_types': manifold_list,
                            'batch_sizes': manifold_batch_sizes
                        }
                        stats_file = os.path.join(data_dir, f"combined_manifold_stats_epoch_{epoch}.json")
                        import json
                        os.makedirs(os.path.dirname(stats_file), exist_ok=True)
                        with open(stats_file, 'w') as f:
                            json.dump(stats, f, indent=2)
                        print(f"Saved combined manifold statistics to {stats_file}")
                    except Exception as e:
                        print(f"Warning: Could not save combined manifold statistics: {e}")
            
            # Cache the combined data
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
            
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            torch.save(cached_data, cache_file)
            print(f"Saved combined-4 data to {cache_file}")

    elif data_type == 'combine-2':
        # Equal split between 2 specific manifold types
        half_batch = batch_size // 2
        
        cache_file = os.path.join(data_dir, f"combined_2_data_epoch_{epoch}.pt")
        
        if (not force) and os.path.exists(cache_file):
            # print(f"Loading cached combined-2 data for epoch {epoch}...")
            cached_data = torch.load(cache_file)
            raw_data = cached_data['raw_data']
            real_lap = cached_data['real_lap']
            labels_tensor = cached_data['labels_tensor']
            real_adj = cached_data['real_adj']
            labeled_indices = cached_data['labeled_indices']
            context_indices = cached_data['context_indices']
            query_indices = cached_data['query_indices']
            real_ev = cached_data['real_ev']
        else:
            print(f"Generating new combined-2 data for epoch {epoch}...")
            
            # Generate data for cylinder and torus
            cylinder_data, cylinder_lap, cylinder_labels, cylinder_adj, cylinder_labeled_idx, cylinder_context_idx, cylinder_query_idx, cylinder_ev = get_or_generate(
                epoch=epoch,
                batch_size=batch_size,
                n_samples=n_samples,
                scale_rbf=scale_rbf,
                k_nn=k_nn,
                device=device,
                label_percent=label_percent,
                context_size=context_size,
                k_feat=k_feat,
                data_dir=data_dir,
                force=force,
                data_type='cylinder',
                args=args
            )
            
            torus_data, torus_lap, torus_labels, torus_adj, torus_labeled_idx, torus_context_idx, torus_query_idx, torus_ev = get_or_generate(
                epoch=epoch,
                batch_size=batch_size,
                n_samples=n_samples,
                scale_rbf=scale_rbf,
                k_nn=k_nn,
                device=device,
                label_percent=label_percent,
                context_size=context_size,
                k_feat=k_feat,
                data_dir=data_dir,
                force=force,
                data_type='torus',
                args=args
            )
            
            # Take half of each batch and combine them
            raw_data = torch.cat([cylinder_data[:half_batch], torus_data[:half_batch]], dim=0)
            real_lap = torch.cat([cylinder_lap[:half_batch], torus_lap[:half_batch]], dim=0)
            labels_tensor = torch.cat([cylinder_labels[:half_batch], torus_labels[:half_batch]], dim=0)
            real_adj = torch.cat([cylinder_adj[:half_batch], torus_adj[:half_batch]], dim=0)
            labeled_indices = torch.cat([cylinder_labeled_idx[:half_batch], torus_labeled_idx[:half_batch]], dim=0)
            context_indices = torch.cat([cylinder_context_idx[:half_batch], torus_context_idx[:half_batch]], dim=0)
            query_indices = torch.cat([cylinder_query_idx[:half_batch], torus_query_idx[:half_batch]], dim=0)
            real_ev = torch.cat([cylinder_ev[:half_batch], torus_ev[:half_batch]], dim=0)
            
            # Cache the combined data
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
            
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            torch.save(cached_data, cache_file)
            print(f"Saved combined-2 data to {cache_file}")

    elif data_type == 'combine-5':
        # Equal split across 5 manifold types
        fifth_batch = batch_size // 5
        remainder = batch_size % 5
        
        cache_file = os.path.join(data_dir, f"combined_5_data_epoch_{epoch}.pt")
        
        if (not force) and os.path.exists(cache_file):
            # print(f"Loading cached combined-5 data for epoch {epoch}...")
            cached_data = torch.load(cache_file)
            raw_data = cached_data['raw_data']
            real_lap = cached_data['real_lap']
            labels_tensor = cached_data['labels_tensor']
            real_adj = cached_data['real_adj']
            labeled_indices = cached_data['labeled_indices']
            context_indices = cached_data['context_indices']
            query_indices = cached_data['query_indices']
            real_ev = cached_data['real_ev']
        else:
            print(f"Generating new combined-5 data for epoch {epoch}...")
            
            # Generate data for 5 manifold types
            manifold_types = ['swiss_roll', 'sphere', 'cylinder', 'torus', 'cone']
            all_data = {}
            
            for manifold_type in manifold_types:
                data, lap, labels, adj, labeled_idx, context_idx, query_idx, ev = get_or_generate(
                    epoch=epoch,
                    batch_size=batch_size,
                    n_samples=n_samples,
                    scale_rbf=scale_rbf,
                    k_nn=k_nn,
                    device=device,
                    label_percent=label_percent,
                    context_size=context_size,
                    k_feat=k_feat,
                    data_dir=data_dir,
                    force=force,
                    data_type=manifold_type,
                    args=args
                )
                all_data[manifold_type] = {
                    'data': data, 'lap': lap, 'labels': labels, 'adj': adj,
                    'labeled_idx': labeled_idx, 'context_idx': context_idx,
                    'query_idx': query_idx, 'ev': ev
                }
            
            # Combine data from all 5 manifolds
            raw_data_parts = []
            real_lap_parts = []
            labels_tensor_parts = []
            real_adj_parts = []
            labeled_indices_parts = []
            context_indices_parts = []
            query_indices_parts = []
            real_ev_parts = []
            
            for i, manifold_type in enumerate(manifold_types):
                m_data = all_data[manifold_type]
                batch_size_for_manifold = fifth_batch + (1 if i < remainder else 0)
                
                raw_data_parts.append(m_data['data'][:batch_size_for_manifold])
                real_lap_parts.append(m_data['lap'][:batch_size_for_manifold])
                labels_tensor_parts.append(m_data['labels'][:batch_size_for_manifold])
                real_adj_parts.append(m_data['adj'][:batch_size_for_manifold])
                labeled_indices_parts.append(m_data['labeled_idx'][:batch_size_for_manifold])
                context_indices_parts.append(m_data['context_idx'][:batch_size_for_manifold])
                query_indices_parts.append(m_data['query_idx'][:batch_size_for_manifold])
                real_ev_parts.append(m_data['ev'][:batch_size_for_manifold])
            
            # Concatenate all parts
            raw_data = torch.cat(raw_data_parts, dim=0)
            real_lap = torch.cat(real_lap_parts, dim=0)
            labels_tensor = torch.cat(labels_tensor_parts, dim=0)
            real_adj = torch.cat(real_adj_parts, dim=0)
            labeled_indices = torch.cat(labeled_indices_parts, dim=0)
            context_indices = torch.cat(context_indices_parts, dim=0)
            query_indices = torch.cat(query_indices_parts, dim=0)
            real_ev = torch.cat(real_ev_parts, dim=0)
            
            # Cache the combined data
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
            
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            torch.save(cached_data, cache_file)
            print(f"Saved combined-5 data to {cache_file}")
    
    else:
        raise ValueError(f"Unknown data_type: {data_type}")

    # Add Gaussian noise if add_noises > 0 (for non-image data types)
    if add_noises > 0:
        # Get the original shape and add 7 additional noise dimensions
        batch_size_cur, n_nodes, orig_dim = raw_data.shape
        noise_shape = (batch_size_cur, n_nodes, 7)
        
        # Generate Gaussian noise with scale controlled by add_noises parameter
        noise = torch.randn(noise_shape, device=raw_data.device) * add_noises
        
        # Concatenate the original data with the noise along the last dimension
        augmented_raw_data = torch.cat([raw_data, noise], dim=2)
        
        return augmented_raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev
    
    return raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev

k = 10

def data_generation(
    args=None,
    model=None,
    n_samples=100,
    batch_size=550,
    raw_dim=3,         
    k_feat=4,
    # Lap model parameters:
    lap_n_layer=4, lap_n_head=2, lap_var=0.1,
    # PE model parameters:
    pe_n_layer=6, pe_n_head=4, pe_var=0.1,
    # ICL parameters:
    n_layer_icl=2, kernel='linear', label_percent=100, context_size=99,
    # Optimizer settings:
    lr=lr, n_epochs=201,
    # RBF adjacency scale:
    scale_rbf=10,
    # Loss weights:
    lap_weight=1.0, pe_weight=1.0, icl_weight=1.0,
    test_mode=0,
    data_cache_dir=DATA_CONFIG['data_cache_dir'],
):
    from tqdm import tqdm
    # 计算当前进程需要训练的epoch范围
    stride = n_epochs // args.slurm_tasks
    start_epoch = args.slurm_id * stride
    end_epoch = min(args.slurm_id * stride + stride, n_epochs)
    # data_cache_dir = 
    if (args.data_type!='combine'):
        force =True
    else:
        force =True
    for epoch in tqdm(range(start_epoch,end_epoch)):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        raw_data, real_lap, labels_tensor, real_adj,labeled_indices, context_indices, query_indices, real_ev = get_or_generate(
            epoch=epoch,  # Using new data for each epoch
            batch_size=batch_size,
            n_samples=n_samples,
            scale_rbf=scale_rbf,
            k_nn=6,
            device=device,
            label_percent=label_percent,
            context_size=context_size,
            k_feat=k_feat,
            data_dir=data_cache_dir,
            force=force,
            data_type=args.data_type,
            args=args)
    
    return 

import torch
import numpy as np

def add_gaussian_noise(raw_data, noise_level=0.1, device=None):
    """
    添加高斯噪声到原始数据
    
    Args:
        raw_data: 输入数据 [batch_size, n_samples, feature_dim]
        noise_level: 噪声强度 (标准差)
        device: 计算设备
    
    Returns:
        添加噪声后的数据
    """
    if device is None:
        device = raw_data.device
    
    raw_data = raw_data.to(device)
    noise = torch.randn_like(raw_data, device=device) * noise_level
    noisy_data = raw_data + noise
    
    return noisy_data

def add_uniform_noise(raw_data, noise_level=0.1, device=None):
    """
    添加均匀分布噪声到原始数据
    
    Args:
        raw_data: 输入数据 [batch_size, n_samples, feature_dim]
        noise_level: 噪声强度 (噪声范围为 [-noise_level, noise_level])
        device: 计算设备
    
    Returns:
        添加噪声后的数据
    """
    if device is None:
        device = raw_data.device
    
    raw_data = raw_data.to(device)
    noise = (torch.rand_like(raw_data, device=device) - 0.5) * 2 * noise_level
    noisy_data = raw_data + noise
    
    return noisy_data

def add_salt_pepper_noise(raw_data, noise_prob=0.1, salt_val=1.0, pepper_val=-1.0, device=None):
    """
    添加椒盐噪声到原始数据
    
    Args:
        raw_data: 输入数据 [batch_size, n_samples, feature_dim]
        noise_prob: 噪声概率 (每个像素被噪声影响的概率)
        salt_val: 盐噪声值 (高值)
        pepper_val: 椒噪声值 (低值)
        device: 计算设备
    
    Returns:
        添加噪声后的数据
    """
    if device is None:
        device = raw_data.device
    
    raw_data = raw_data.to(device)
    noisy_data = raw_data.clone()
    
    # 生成噪声掩码
    noise_mask = torch.rand_like(raw_data, device=device) < noise_prob
    salt_mask = torch.rand_like(raw_data, device=device) > 0.5
    
    # 应用椒盐噪声
    noisy_data[noise_mask & salt_mask] = salt_val
    noisy_data[noise_mask & ~salt_mask] = pepper_val
    
    return noisy_data

def add_adaptive_noise(raw_data, noise_level=0.1, adaptive_factor=0.1, device=None):
    """
    添加自适应噪声（噪声强度与数据值成比例）
    
    Args:
        raw_data: 输入数据 [batch_size, n_samples, feature_dim]
        noise_level: 基础噪声强度
        adaptive_factor: 自适应因子（噪声如何随数据值变化）
        device: 计算设备
    
    Returns:
        添加噪声后的数据
    """
    if device is None:
        device = raw_data.device
    
    raw_data = raw_data.to(device)
    
    # 计算自适应噪声强度
    data_magnitude = torch.abs(raw_data)
    adaptive_noise_level = noise_level * (1 + adaptive_factor * data_magnitude)
    
    noise = torch.randn_like(raw_data, device=device) * adaptive_noise_level
    noisy_data = raw_data + noise
    
    return noisy_data

def add_feature_dropout_noise(raw_data, dropout_prob=0.1, device=None):
    """
    添加特征丢弃噪声（随机将某些特征设为0）
    
    Args:
        raw_data: 输入数据 [batch_size, n_samples, feature_dim]
        dropout_prob: 丢弃概率
        device: 计算设备
    
    Returns:
        添加噪声后的数据
    """
    if device is None:
        device = raw_data.device
    
    raw_data = raw_data.to(device)
    dropout_mask = torch.rand_like(raw_data, device=device) > dropout_prob
    noisy_data = raw_data * dropout_mask.float()
    
    return noisy_data

def add_correlated_noise(raw_data, noise_level=0.1, correlation=0.5, device=None):
    """
    添加相关噪声（噪声在特征维度上有相关性）
    
    Args:
        raw_data: 输入数据 [batch_size, n_samples, feature_dim]
        noise_level: 噪声强度
        correlation: 噪声相关性强度 (0-1)
        device: 计算设备
    
    Returns:
        添加噪声后的数据
    """
    if device is None:
        device = raw_data.device
    
    raw_data = raw_data.to(device)
    batch_size, n_samples, feature_dim = raw_data.shape
    
    # 生成独立噪声
    independent_noise = torch.randn_like(raw_data, device=device)
    
    # 生成共同噪声（在特征维度上共享）
    common_noise = torch.randn(batch_size, n_samples, 1, device=device).expand(-1, -1, feature_dim)
    
    # 组合噪声
    noise = (1 - correlation) * independent_noise + correlation * common_noise
    noise = noise * noise_level
    
    noisy_data = raw_data + noise
    
    return noisy_data

def add_outlier_noise(raw_data, outlier_prob=0.05, outlier_magnitude=3.0, device=None):
    """
    添加离群点噪声（随机添加极值）
    
    Args:
        raw_data: 输入数据 [batch_size, n_samples, feature_dim]
        outlier_prob: 离群点概率
        outlier_magnitude: 离群点幅度（相对于数据标准差的倍数）
        device: 计算设备
    
    Returns:
        添加噪声后的数据
    """
    if device is None:
        device = raw_data.device
    
    raw_data = raw_data.to(device)
    noisy_data = raw_data.clone()
    
    # 计算数据统计
    data_std = torch.std(raw_data, dim=[0, 1], keepdim=True)
    data_mean = torch.mean(raw_data, dim=[0, 1], keepdim=True)
    
    # 生成离群点掩码
    outlier_mask = torch.rand_like(raw_data, device=device) < outlier_prob
    
    # 生成离群点值
    outlier_direction = torch.sign(torch.randn_like(raw_data, device=device))
    outlier_values = data_mean + outlier_direction * outlier_magnitude * data_std
    
    # 应用离群点
    noisy_data[outlier_mask] = outlier_values[outlier_mask]
    
    return noisy_data

def add_altitude_noise(raw_data, base_level=0.1, altitude_factor=0.02, device=None):
    """
    添加高度相关的噪声（噪声强度随样本位置变化）
    
    Args:
        raw_data: 输入数据 [batch_size, n_samples, feature_dim]
        base_level: 基础噪声水平
        altitude_factor: 高度因子，控制噪声随位置变化的程度
        device: 计算设备
    
    Returns:
        添加高度相关噪声后的数据
    """
    if device is None:
        device = raw_data.device
    
    raw_data = raw_data.to(device)
    batch_size, n_samples, feature_dim = raw_data.shape
    
    # 创建高度相关的噪声强度
    altitude_weights = torch.arange(n_samples, device=device, dtype=torch.float32)
    altitude_weights = altitude_weights / (n_samples - 1)  # 归一化到 [0, 1]
    noise_levels = base_level * (1 + altitude_factor * altitude_weights)
    
    # 扩展维度以匹配数据形状
    noise_levels = noise_levels.view(1, n_samples, 1).expand(batch_size, n_samples, feature_dim)
    
    # 生成噪声并应用不同强度
    noise = torch.randn_like(raw_data, device=device) * noise_levels
    noisy_data = raw_data + noise
    
    return noisy_data

def add_progressive_noise(raw_data, start_level=0.05, end_level=0.2, device=None):
    """
    添加渐进式噪声（从起始强度线性增长到结束强度）
    
    Args:
        raw_data: 输入数据 [batch_size, n_samples, feature_dim]
        start_level: 起始噪声强度
        end_level: 结束噪声强度
        device: 计算设备
    
    Returns:
        添加渐进式噪声后的数据
    """
    if device is None:
        device = raw_data.device
    
    raw_data = raw_data.to(device)
    batch_size, n_samples, feature_dim = raw_data.shape
    
    # 创建线性增长的噪声强度
    progress = torch.linspace(0, 1, n_samples, device=device)
    noise_levels = start_level + (end_level - start_level) * progress
    
    # 扩展维度以匹配数据形状
    noise_levels = noise_levels.view(1, n_samples, 1).expand(batch_size, n_samples, feature_dim)
    
    # 生成噪声并应用不同强度
    noise = torch.randn_like(raw_data, device=device) * noise_levels
    noisy_data = raw_data + noise
    
    return noisy_data

def add_smart_noise(raw_data, noise_config=None, device=None):
    """
    增强的智能噪声添加器，支持多种噪声类型和分段处理
    
    Args:
        raw_data: 输入数据 [batch_size, n_samples, feature_dim]
        noise_config: 噪声配置，支持单一配置、分段配置或混合配置
        device: 计算设备
    
    Returns:
        添加噪声后的数据
    
    噪声配置示例:
    1. 单一噪声: {'type': 'gaussian', 'level': 0.1}
    2. 分段噪声: {
        'type': 'segmented', 
        'segments': [
            {'range': [0, 50], 'config': {'type': 'gaussian', 'level': 0.1}},
            {'range': [50, 100], 'config': {'type': 'gaussian', 'level': 0.2}}
        ]
    }
    3. 混合噪声: {
        'type': 'mixed',
        'noise_list': [
            {'type': 'gaussian', 'level': 0.1},
            {'type': 'outlier', 'prob': 0.05}
        ]
    }
    """
    if device is None:
        device = raw_data.device
    
    # 默认配置
    if noise_config is None:
        noise_config = {
            'type': 'gaussian',
            'level': 0.1
        }
    
    raw_data = raw_data.to(device)
    batch_size, n_samples, feature_dim = raw_data.shape
    noise_type = noise_config.get('type', 'gaussian')
    
    # 处理分段噪声
    if noise_type == 'segmented':
        noisy_data = raw_data.clone()
        segments = noise_config.get('segments', [])
        
        for segment in segments:
            start_idx, end_idx = segment['range']
            segment_config = segment['config']
            
            # 处理当前段
            segment_data = raw_data[:, start_idx:end_idx, :]
            noisy_segment = add_smart_noise(segment_data, segment_config, device)
            noisy_data[:, start_idx:end_idx, :] = noisy_segment
        
        return noisy_data
    
    # 处理前后段不同噪声的特殊情况（针对您的用例）
    elif noise_type == 'altitude_split':
        split_point = noise_config.get('split_point', 50)
        first_config = noise_config.get('first_segment', {'type': 'altitude', 'base_level': 0.1})
        second_config = noise_config.get('second_segment', {'type': 'gaussian', 'level': 0.2})
        
        noisy_data = raw_data.clone()
        
        # 前半段使用高度相关噪声
        first_segment = raw_data[:, :split_point, :]
        noisy_first = add_smart_noise(first_segment, first_config, device)
        noisy_data[:, :split_point, :] = noisy_first
        
        # 后半段使用重新初始化的不同强度噪声
        second_segment = raw_data[:, split_point:, :]
        noisy_second = add_smart_noise(second_segment, second_config, device)
        noisy_data[:, split_point:, :] = noisy_second
        
        return noisy_data
    
    # 原有的单一噪声类型处理
    elif noise_type == 'gaussian':
        return add_gaussian_noise(
            raw_data, 
            noise_level=noise_config.get('level', 0.1), 
            device=device
        )
    elif noise_type == 'uniform':
        return add_uniform_noise(
            raw_data, 
            noise_level=noise_config.get('level', 0.1), 
            device=device
        )
    elif noise_type == 'salt_pepper':
        return add_salt_pepper_noise(
            raw_data,
            noise_prob=noise_config.get('prob', 0.1),
            salt_val=noise_config.get('salt_val', 1.0),
            pepper_val=noise_config.get('pepper_val', -1.0),
            device=device
        )
    elif noise_type == 'adaptive':
        return add_adaptive_noise(
            raw_data,
            noise_level=noise_config.get('level', 0.1),
            adaptive_factor=noise_config.get('adaptive_factor', 0.1),
            device=device
        )
    elif noise_type == 'dropout':
        return add_feature_dropout_noise(
            raw_data,
            dropout_prob=noise_config.get('prob', 0.1),
            device=device
        )
    elif noise_type == 'correlated':
        return add_correlated_noise(
            raw_data,
            noise_level=noise_config.get('level', 0.1),
            correlation=noise_config.get('correlation', 0.5),
            device=device
        )
    elif noise_type == 'outlier':
        return add_outlier_noise(
            raw_data,
            outlier_prob=noise_config.get('prob', 0.05),
            outlier_magnitude=noise_config.get('magnitude', 3.0),
            device=device
        )
    elif noise_type == 'altitude':
        return add_altitude_noise(
            raw_data,
            base_level=noise_config.get('base_level', 0.1),
            altitude_factor=noise_config.get('altitude_factor', 0.02),
            device=device
        )
    elif noise_type == 'progressive':
        return add_progressive_noise(
            raw_data,
            start_level=noise_config.get('start_level', 0.05),
            end_level=noise_config.get('end_level', 0.2),
            device=device
        )
    elif noise_type == 'mixed':
        # 组合多种噪声
        noisy_data = raw_data.clone()
        
        for sub_noise in noise_config.get('noise_list', []):
            noisy_data = add_smart_noise(noisy_data, sub_noise, device)
        
        return noisy_data
    else:
        print(f"Unknown noise type: {noise_type}, using gaussian noise")
        return add_gaussian_noise(raw_data, noise_level=0.1, device=device)

def random_reorder_data_simple(raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev, seed=None):
    """
    简化版本：假设索引直接对应样本位置
    
    这个版本假设：
    - labeled_indices, context_indices, query_indices 直接是样本在n_samples维度上的索引
    - 不需要进行二级索引映射
    """
    
    if seed is not None:
        current_state = torch.get_rng_state()
        torch.manual_seed(seed)
    
    batch_size, n_samples = raw_data.shape[0], raw_data.shape[1]
    device = raw_data.device
    
    reordered_raw_data = torch.zeros_like(raw_data)
    reordered_real_lap = torch.zeros_like(real_lap)
    reordered_labels_tensor = torch.zeros_like(labels_tensor)
    reordered_real_adj = torch.zeros_like(real_adj)
    reordered_real_ev = torch.zeros_like(real_ev)
    
    reordered_labeled_indices = torch.zeros_like(labeled_indices)
    reordered_context_indices = torch.zeros_like(context_indices)
    reordered_query_indices = torch.zeros_like(query_indices)
    
    for b in range(batch_size):
        # 生成随机排列
        perm = torch.randperm(n_samples, device=device)
        
        # 创建逆排列映射
        inverse_perm = torch.zeros(n_samples, dtype=torch.long, device=device)
        inverse_perm[perm] = torch.arange(n_samples, device=device)
        
        # 重排序数据
        reordered_raw_data[b] = raw_data[b][perm]
        reordered_labels_tensor[b] = labels_tensor[b][perm]
        reordered_real_ev[b] = real_ev[b][perm]
        
        # 重排序矩阵（行和列都要重排序）
        reordered_real_lap[b] = real_lap[b][perm][:, perm]
        reordered_real_adj[b] = real_adj[b][perm][:, perm]
        
        # 直接重映射索引
        reordered_labeled_indices[b] = inverse_perm[labeled_indices[b]]
        reordered_context_indices[b] = inverse_perm[context_indices[b]]
        reordered_query_indices[b] = inverse_perm[query_indices[b]]
    
    if seed is not None:
        torch.set_rng_state(current_state)
    
    return (reordered_raw_data, reordered_real_lap, reordered_labels_tensor, 
            reordered_real_adj, reordered_labeled_indices, reordered_context_indices, 
            reordered_query_indices, reordered_real_ev)


def train_end_to_end_lap_pe_icl(
    args=None,
    model=None,
    n_samples=100,
    batch_size=550,
    raw_dim=3,         
    k_feat=4,
    # Lap model parameters:
    lap_n_layer=4, lap_n_head=2, lap_var=0.1,
    # PE model parameters:
    pe_n_layer=6, pe_n_head=4, pe_var=0.1,
    # ICL parameters:
    n_layer_icl=2, kernel='linear', label_percent=100, context_size=99,
    # Optimizer settings:
    lr=lr, n_epochs=201,
    # RBF adjacency scale:
    scale_rbf=10,
    # Loss weights:
    lap_weight=1.0, pe_weight=1.0, icl_weight=1.0,
    test_mode=0,
    force=False,
    save_path=None,
    stage = None
):
    factor = args.factor
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if (model==None):
        model = EndToEndLapPEICLTransformer(
            n_samples=n_samples,
            raw_dim=raw_dim,
            lap_n_layer=lap_n_layer, lap_n_head=lap_n_head, lap_var=lap_var,
            pe_n_layer=pe_n_layer, pe_n_head=pe_n_head, pe_var=pe_var,
            n_layer_icl=n_layer_icl, kernel=args.kernel, n_categories=2, pe_dim=k_feat,
            lap_weight=lap_weight, pe_weight=pe_weight, icl_weight=icl_weight,use_ff=args.use_ff,
            icl_type = args.icl_type,use_cf = args.use_cf,
        ).to(device)
    else:
        pass
    if (stage == 'stage3'):
        if (args.run_stage3_optimizer_type == 0):
            # 只优化 ICL 部分，冻结 PE 和 Lap 部分
            icl_params = []
            for name, param in model.named_parameters():
                if 'icl_tf' in name:
                    icl_params.append(param)
                    param.requires_grad = True
                else:  # PE 和 Lap 部分
                    param.requires_grad = False
            
            optimizer = torch.optim.AdamW(icl_params, lr=lr, betas=(0.9, 0.99), weight_decay=0.001)
            print(f"Stage3 optimizer type 0: 仅优化 ICL 参数 ({len(icl_params)} 个参数)")
        
        elif (args.run_stage3_optimizer_type == 1):
            # 优化 ICL 和 PE 部分，冻结 Lap 部分
            icl_pe_params = []
            for name, param in model.named_parameters():
                if 'icl_tf' in name or 'pe_model' in name:
                    icl_pe_params.append(param)
                    param.requires_grad = True
                else:  # Lap 部分
                    param.requires_grad = False
            
            optimizer = torch.optim.AdamW(icl_pe_params, lr=lr, betas=(0.9, 0.99), weight_decay=0.001)
            print(f"Stage3 optimizer type 1: 优化 ICL 和 PE 参数 ({len(icl_pe_params)} 个参数)")
        
        elif (args.run_stage3_optimizer_type == 2):
            # 优化 ICL 和 Lap 部分，冻结 PE 部分
            icl_lap_params = []
            for name, param in model.named_parameters():
                if 'icl_tf' in name or 'lap_model' in name:
                    icl_lap_params.append(param)
                    param.requires_grad = True
                else:  # PE 部分
                    param.requires_grad = False
            
            optimizer = torch.optim.AdamW(icl_lap_params, lr=lr, betas=(0.9, 0.99), weight_decay=0.001)
            print(f"Stage3 optimizer type 2: 优化 ICL 和 Lap 参数 ({len(icl_lap_params)} 个参数)")
        
        elif (args.run_stage3_optimizer_type == 3):
            # 使用不同的学习率优化各部分参数
            icl_params = {'params': []}
            pe_params = {'params': [], 'lr': lr * 0.1}  # PE 部分降低学习率
            lap_params = {'params': [], 'lr': lr * 0.01}  # Lap 部分更低学习率
            
            for name, param in model.named_parameters():
                if 'icl_tf' in name:
                    icl_params['params'].append(param)
                elif 'pe_model' in name:
                    pe_params['params'].append(param)
                else:  # Lap 部分
                    lap_params['params'].append(param)
            
            optimizer = torch.optim.AdamW(
                [icl_params, pe_params, lap_params], 
                lr=lr, betas=(0.9, 0.99), weight_decay=0.001
            )
            print(f"Stage3 optimizer type 3: 使用不同学习率 - ICL: {lr}, PE: {lr * 0.1}, Lap: {lr * 0.01}")
        elif (args.run_stage3_optimizer_type == 4):
            # 使用不同的学习率优化各部分参数
            icl_params = {'params': []}
            pe_params = {'params': [], 'lr': lr * 0.01}  # PE 部分降低学习率
            lap_params = {'params': [], 'lr': lr * 0.1}  # Lap 部分更低学习率
            
            for name, param in model.named_parameters():
                if 'icl_tf' in name:
                    icl_params['params'].append(param)
                elif 'pe_model' in name:
                    pe_params['params'].append(param)
                else:  # Lap 部分
                    lap_params['params'].append(param)
            
            optimizer = torch.optim.AdamW(
                [icl_params, pe_params, lap_params], 
                lr=lr, betas=(0.9, 0.99), weight_decay=0.001
            )
            print(f"Stage3 optimizer type 3: 使用不同学习率 - ICL: {lr}, PE: {lr * 0.1}, Lap: {lr * 0.01}")
        elif (args.run_stage3_optimizer_type == 5):
            # 使用不同的学习率优化各部分参数
            icl_params = {'params': []}
            pe_params = {'params': [], 'lr': lr * 0.01}  # PE 部分降低学习率
            lap_params = {'params': [], 'lr': lr * 0.01}  # Lap 部分更低学习率
            
            for name, param in model.named_parameters():
                if 'icl_tf' in name:
                    icl_params['params'].append(param)
                elif 'pe_model' in name:
                    pe_params['params'].append(param)
                else:  # Lap 部分
                    lap_params['params'].append(param)
            
            optimizer = torch.optim.AdamW(
                [icl_params, pe_params, lap_params], 
                lr=lr, betas=(0.9, 0.99), weight_decay=0.001
            )
            print(f"Stage3 optimizer type 3: 使用不同学习率 - ICL: {lr}, PE: {lr * 0.1}, Lap: {lr * 0.01}")
        else:
            # 默认情况：平等优化所有参数
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.001)
            print(f"Stage3 optimizer type {args.run_stage3_optimizer_type}: 平等优化所有参数")
    else:
        # 对于其他阶段，使用默认优化器优化所有参数
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.001)
        print(f"Stage {stage}: 优化所有参数")
    # Initialize best model tracking
    best_model = None
    prev_test_acc = 0.0
    # Logs for monitoring
    losses_over_time = []
    lap_losses_log = []
    pe_losses_log = []
    icl_losses_log = []
    icl_acc_log = []
    for epoch in range(n_epochs):
        if epoch % 1 == 0:
            # Get or generate data for raw data, Laplacian, and adjacency
            data_cache_dir = DATA_CONFIG['data_cache_dir']
            raw_data, real_lap, labels_tensor, real_adj,labeled_indices, context_indices, query_indices, real_ev = get_or_generate(
                epoch=epoch % args.dataset_size,  # Using new data for each epoch
                batch_size=batch_size,
                n_samples=n_samples,
                scale_rbf=scale_rbf,
                k_nn=6,
                device=device,
                label_percent=label_percent,
                context_size=context_size,
                k_feat=k_feat,
                data_dir=data_cache_dir,
                force=force,
                data_type=args.data_type,
                add_noises=args.add_noises,
                args=args)
            # print(raw_data)

        # raw_data, real_lap, labels_tensor, real_adj,labeled_indices, context_indices, query_indices, real_ev = random_reorder_data_simple(raw_data, real_lap, labels_tensor, real_adj,labeled_indices, context_indices, query_indices, real_ev)
        import pdb
        # pdb.set_trace()

        import random
        # if (random.random()>0.5):
        #     labels_tensor = 1 - labels_tensor
        
        idx = torch.randperm(raw_data.size(1))  # 生成随机索引 (0 ~ B-1)
        # raw_data = raw_data[:,idx]
        # labels_tensor = labels_tensor[:,idx]
        # real_ev = real_ev[:,idx]
        # import pdb
        # pdb.set_trace()
        sample_ctx = random.choice([3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39])
        # 构建标记与未标记集合
        # print(label_percent)
        n_labeled = int(n_samples * label_percent / 100)
        labeled_indices = torch.stack([torch.randperm(n_samples)[:n_labeled] for _ in range(batch_size)], dim=0).to(device)
        context_indices = torch.stack([torch.randperm(n_labeled)[:sample_ctx] for _ in range(batch_size)], dim=0).to(device)
        all_indices = torch.arange(n_labeled).expand(batch_size, n_labeled).to(device)
        mask = torch.zeros(batch_size, n_labeled, dtype=torch.bool).to(device)
        
        for i in range(batch_size):
            mask[i].scatter_(0, context_indices[i], True)
        # import pdb
        # pdb.set_trace()
        query_indices = all_indices[~mask].view(batch_size, n_labeled - sample_ctx).to(device)

        real_ev = real_ev.to(device)
        real_lap = real_lap.to(device)
        # raw_data = raw_data.add(noise)
        add_noise_type_list = ['gaussian', 'uniform', 'adaptive', 'salt_pepper', 'dropout', 'correlated', 'outlier', 'mixed']
        noise_config = {
        'type': 'segmented',
        'segments': [
            {'range': [0, 50], 'config': {'type': 'progressive', 'start_level':2.5 * factor, 'end_level': 5* factor}},
            {'range': [50, 100], 'config': {'type': 'progressive', 'start_level':7.5 * factor, 'end_level': 10* factor}}
            ]
        }
        if  epoch == 0:
            print(noise_config)
        # raw_data = add_smart_noise(raw_data, noise_config, device)
        # raw_data = F.normalize(raw_data, p=2, dim=-1)
        raw_data = raw_data.to(device)
        # raw_data = raw_data * 0
        # random_tensor = torch.rand_like(rawraw_data_data)
        # raw_data = raw_data * random_tensor
        # print(raw_data)
        # 
        # print(raw_data[0][0])
        # print(labels_tensor[0])
        model.train()
        optimizer.zero_grad()
        # print(test_mode)
        # print(labels_tensor.shape)
        import pdb
        # pdb.set_trace()
        if (test_mode==-1):
            icl_weight=1
            if (epoch<0):
                pe_weight=1
                lap_weight=1
            else:  
                pe_weight=0
                lap_weight=0
            Z_lap_out, Z_pe_out = model.forward(raw_data)
            # print(Z_lap_out)
        elif (test_mode==0):
            icl_weight=1
            pe_weight=1
            lap_weight=1
            Z_lap_out, Z_pe_out = model.forward(raw_data)
        elif test_mode == 1:
            icl_weight=0
            pe_weight=1
            lap_weight=1
            Z_lap_out, Z_pe_out = model.forward(raw_data)
        elif(test_mode == 2):
            icl_weight = 0
            pe_weight = 1
            lap_weight = 0
            Z_lap_out, Z_pe_out = model.forward(raw_data)
        elif(test_mode==3):
            icl_weight=1
            pe_weight=0
            lap_weight=0
            Z_lap_out, Z_pe_out = model.forward(raw_data,real_ev= real_ev)
        elif(test_mode==4):
            icl_weight = 0
            pe_weight = 0
            lap_weight = 1
            Z_lap_out, Z_pe_out = model.forward(raw_data)
        elif(test_mode==5):
            icl_weight=1
            pe_weight=1
            lap_weight=0
            Z_lap_out, Z_pe_out = model.forward(raw_data,real_lap)
        else:
            Z_lap_out, Z_pe_out = model.forward(raw_data)


        if hasattr(model, 'module'):
            # DataParallel case - access through .module
            model_dim = model.module.model_dim
        else:
            # Single GPU case - direct access
            model_dim = model.model_dim

        # Extract predicted Laplacian and eigenvectors
        pred_lap = Z_lap_out[:, :, model_dim:model_dim + n_samples]
        pred_ev = Z_pe_out[:, :, -k_feat:]
        # if epoch % 10 ==0:
        #     print('pred_lap',pred_lap)
        #     print('pred_ev',pred_ev)
        pred_ev_norm = pred_ev / (torch.norm(pred_ev, p=2, dim=2, keepdim=True) + 1e-8)

        # import pdb
        # pdb.set_trace()

        if(test_mode==6):
            lap_loss = torch.tensor(0.0)
            pe_loss = torch.tensor(0.0)
        else:
        # Calculate losses
            # print(pred_lap.dtype)
            # print(real_lap)
            lap_loss = torch.mean(torch.sqrt(torch.sum((pred_lap - real_lap) ** 2, dim=[1,2]) + 1e-8))
            real_ev_norm = real_ev / (torch.norm(real_ev, p=2, dim=2, keepdim=True) + 1e-8)
            diff_pos = torch.norm(pred_ev_norm - real_ev_norm, p=2, dim=2) ** 2
            diff_neg = torch.norm(-pred_ev_norm - real_ev_norm, p=2, dim=2) ** 2
            pe_loss = torch.mean(torch.min(diff_pos, diff_neg))
        # Step 4: Use embedding from generate_in_context_swiss_roll_graphs for ICL loss
        if icl_weight <= 0:
            icl_query_loss = 0 * pe_loss
            icl_query_acc = torch.tensor(0.0)
        else:
            underlying_model = model.module if hasattr(model, 'module') else model
            
            if(test_mode==6):
                # Directly use the ICL model with the in-context embeddings
                pe_weight = lap_weight = 0
                icl_total_loss, _, icl_query_loss, icl_query_acc, _ = underlying_model.icl_tf.train_step(
                    pe_features=pred_ev_norm,  # Use in-context embeddings
                    labels=labels_tensor,
                    labeled_indices=labeled_indices,
                    context_indices=context_indices,
                    query_indices=query_indices
                )
            else:
                labeled_indices = labeled_indices.to(device)
                context_indices = context_indices.to(device)
                raw_data = raw_data.to(device)
                query_indices = query_indices.to(device)
                labels_tensor = labels_tensor.to(device)
                # Directly use the ICL model with the in-context embeddings
                icl_total_loss, _, icl_query_loss, icl_query_acc, _ = underlying_model.icl_tf.train_step(
                    pe_features=pred_ev_norm,  # Use in-context embeddings
                    labels=labels_tensor,
                    labeled_indices=labeled_indices,
                    context_indices=context_indices,
                    query_indices=query_indices
                )

        import pdb
        # icl_weight = 0
        # pdb.set_trace()
        if (lap_loss!=0):
            total_loss = (lap_weight * lap_loss + 
                        pe_weight * pe_loss + 
                        icl_weight * icl_query_loss)
        else:
            total_loss = (pe_weight * pe_loss + 
                        icl_weight * icl_query_loss)

        # def pe_regularization_loss(pred_ev):
        #     """
        #     防止PE退化为少数几个固定模式
        #     """
        #     B, N, D = pred_ev.shape
            
        #     # 1. 熵正则化：鼓励PE分布的多样性
        #     pe_flat = pred_ev.view(-1, D)
        #     pe_var = torch.var(pe_flat, dim=0)
        #     entropy_loss = -torch.mean(torch.log(pe_var + 1e-8))
            
        #     # 2. 反聚类损失：惩罚PE聚集为少数几个簇
        #     unique_penalty = 0
        #     for d in range(D):
        #         values = pred_ev[:, :, d].flatten()
        #         unique_values = torch.unique(values)
        #         if len(unique_values) < N * B * 0.1:  # 如果唯一值过少
        #             unique_penalty += 1.0
            
        #     return entropy_loss + unique_penalty
        # def add_pe_noise(pred_ev, noise_std=0.01):
        #     """
        #     在PE中添加小量噪声，防止完全相同的输出
        #     """
        #     noise = torch.randn_like(pred_ev) * noise_std
        #     return pred_ev + noise
        # pe_regularization_loss_add = pe_regularization_loss(pred_ev)

        # import pdb
        # pdb.set_trace()
        total_loss = total_loss
        # Backward pass and optimization
        total_loss.backward()
        optimizer.step()
        
        # Log metrics
        losses_over_time.append(total_loss.item())
        lap_losses_log.append(lap_loss.item())
        pe_losses_log.append(pe_loss.item())
        icl_losses_log.append(icl_query_loss.item())
        icl_acc_log.append(icl_query_acc.item())
        
        # Report progress
        if epoch % 100 == 0:
            print(f"Epoch {epoch:03d} | Total: {total_loss.item():.4f} | Lap: {lap_loss.item():.4f} | "
                  f"PE: {pe_loss.item():.4f} | ICL: {icl_query_loss.item():.4f} | Acc: {icl_query_acc.item():.3f}")
        # test_pr
        # Report progress and perform validation
        if epoch % 100 == 0 and epoch != 0:
            if save_path is not None:
                # Run validation test to get accuracy
                with torch.no_grad():
                    model.eval()
                    # Create a copy of arguments for testing
                    test_args = copy.deepcopy(args)
                
                    # Run a quick test to get validation accuracy
                    _, test_logs = test_end_to_end_lap_pe_icl_only(
                        args=test_args,
                        model=model,
                        n_samples=n_samples,
                        batch_size=batch_size,
                        raw_dim=raw_dim,
                        k_feat=k_feat,
                        lap_n_layer=lap_n_layer, lap_n_head=lap_n_head, lap_var=lap_var,
                        pe_n_layer=pe_n_layer, pe_n_head=pe_n_head, pe_var=pe_var,
                        n_layer_icl=n_layer_icl, kernel=args.kernel, 
                        label_percent=label_percent, context_size=context_size,
                        lr=lr, n_epochs=1,  # Just 1 epoch for validation
                        scale_rbf=scale_rbf,
                        lap_weight=lap_weight, pe_weight=pe_weight, icl_weight=icl_weight,
                        test_mode=test_mode if hasattr(args, 'test_mode') else 0,train_epoch=epoch,
                    )
                    
                    # Extract the ICL accuracy as our test metric
                    # Average all ICL accuracies across different context sizes
                    all_icl_accs = []
                    for ctx_size in test_logs['results']:
                        all_icl_accs.extend(test_logs['results'][ctx_size]['icl_accs'])
                    
                    test_acc = sum(all_icl_accs) / len(all_icl_accs) if all_icl_accs else 0.0
                    
                    # Save the model if it's better than previous best
                    if test_acc > prev_test_acc:
                        print(f"New best model found! Acc: {test_acc:.4f} (prev: {prev_test_acc:.4f})")
                        best_model = copy.deepcopy(model)
                        prev_test_acc = test_acc
                        import pdb
                        # pdb.set_trace()
                        # Save the current best model
                        # checkpoint_path = f"{save_path}_best_epoch_{epoch}_acc_{test_acc:.4f}"
                        # model.save_model(checkpoint_path)
                        # print(f"Saved? best model to {checkpoint_path}")
                    
                    # Return to training mode
                    model.train()
            
            print(f"Epoch {epoch:03d} | Total: {total_loss.item():.4f} | Lap: {lap_loss.item():.4f} | "
                f"PE: {pe_loss.item():.4f} | ICL: {icl_query_loss.item():.4f} | Acc: {icl_query_acc.item():.3f}")

    logs = {
        'total_loss': losses_over_time,
        'lap_loss': lap_losses_log,
        'pe_loss': pe_losses_log,
        'icl_loss': icl_losses_log,
        'icl_acc': icl_acc_log
    }
    
    # 添加PE cosine similarity日志
    if 'pe_cosine_logs' in locals():
        logs['pe_cosine_similarity'] = pe_cosine_logs
    
    return model, logs


    # Return the best model if available, otherwise return the final model
    if best_model is not None:
        print(f"Returning best model with validation accuracy: {prev_test_acc:.4f}")
        return best_model, {
            'total_loss': losses_over_time,
            'lap_loss': lap_losses_log,
            'pe_loss': pe_losses_log,
            'icl_loss': icl_losses_log,
            'icl_acc': icl_acc_log,
            'best_test_acc': prev_test_acc
        }
    
    return model, {
        'total_loss': losses_over_time,
        'lap_loss': lap_losses_log,
        'pe_loss': pe_losses_log,
        'icl_loss': icl_losses_log,
        'icl_acc': icl_acc_log
    }
 


def test_end_to_end_lap_pe_icl_only(
    args=None,
    model=None,
    n_samples=100,
    batch_size=550,
    raw_dim=3,         
    k_feat=4,
    # Lap model parameters:
    lap_n_layer=4, lap_n_head=2, lap_var=0.1,
    # PE model parameters:
    pe_n_layer=6, pe_n_head=4, pe_var=0.1,
    # ICL parameters:
    n_layer_icl=2, kernel='linear', label_percent=50, context_size=99,
    # Optimizer settings:
    lr=0.0005, n_epochs=201,
    # RBF adjacency scale:
    scale_rbf=10,
    # Loss weights:
    lap_weight=1.0, pe_weight=1.0, icl_weight=1.0,
    test_mode=0,
    test_seed=99999,
    force=False,
    # PE测试参数
    test_pe_classifiers=False,
    pe_test_batches=3,
    pe_k_neighbors=5,
    # VGG-PE测试参数
    test_vgg_pe_classifiers=True,
    train_epoch=99999,
):
    import json
    import os
    import numpy as np
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    factor = args.factor
    
    # Create results directory
    results_dir = "/work/jf381/code/code/icl_cache"
    os.makedirs(results_dir, exist_ok=True)
    
    # Prepare JSON file path
    json_filename = f"pe_similarity_results_seed_{args.seed}.json"
    json_filepath = os.path.join(results_dir, json_filename)
    
    # Load existing data or initialize new structure
    if os.path.exists(json_filepath):
        try:
            with open(json_filepath, 'r') as f:
                comprehensive_logs = json.load(f)
            print(f"Loaded existing results from: {json_filepath}")
        except Exception as e:
            print(f"Failed to load existing file, creating new one: {str(e)}")
            comprehensive_logs = {}
    else:
        comprehensive_logs = {}
    
    # Ensure required structure exists
    if 'seed' not in comprehensive_logs:
        comprehensive_logs['seed'] = args.seed
    if 'model_seed' not in comprehensive_logs:
        comprehensive_logs['model_seed'] = getattr(args, 'model_seed', None)
    if 'config' not in comprehensive_logs:
        comprehensive_logs['config'] = {}
    if 'epochs' not in comprehensive_logs:
        comprehensive_logs['epochs'] = {}  # Changed to dict with epoch as key
    if 'final_summary' not in comprehensive_logs:
        comprehensive_logs['final_summary'] = {}
    
    # Update config
    comprehensive_logs['config'].update({
        'n_samples': n_samples,
        'batch_size': batch_size,
        'data_type': args.data_type,
        'test_mode': test_mode,
        'factor': factor,
        'k_feat': k_feat,
        'test_seed': test_seed,
        'context_sizes': []  # Will be filled later
    })
    
    # Logs for monitoring
    losses_over_time = []
    lap_losses_log = []
    pe_losses_log = []
    icl_losses_log = []
    icl_acc_log = []
    args.faster_test = True
    args.test_samples = 1
    
    # Define context sizes based on test speed preference
    if args.faster_test:
        context_sizes_list = [3,5,10,15,20,39]
        label_percent = 100
        test_samples = args.test_samples
    else:
        context_sizes_list = [context_size]
        context_sizes_list = [3,5,10,15,20,39]
        label_percent = 100
        test_samples = args.test_samples
    
    # Store context sizes in config
    comprehensive_logs['config']['context_sizes'] = context_sizes_list
    
    # Storage dictionary for results
    results = {}
    pe_classifier_results = {}
    vgg_pe_classifier_results = {}
    
    for ctx_size in context_sizes_list:
        results[ctx_size] = {
            'icl_accs': [],
            'icl_losses': []
        }
        pe_classifier_results[ctx_size] = {
            'knn': [], 'linear': [], 'mlp': []
        }
        vgg_pe_classifier_results[ctx_size] = {
            'vgg_knn': [], 'vgg_linear': [], 'pe_knn': [], 'pe_linear': [], 'pe_mlp': []
        }

    # Save original data_type and manifold list
    original_data_type = args.data_type
    original_manifold_list = args.manifold_list
    original_manifold_threshold = args.manifold_list_threshold if hasattr(args, 'manifold_list_threshold') else None
    original_target_ratio = args.manifold_list_target_ratio if hasattr(args, 'manifold_list_target_ratio') else None

    # Set test data type and manifold list if specified
    if args.test_manifold_list is not None and args.test_manifold_list != "":
        args.data_type = args.test_data_type
        args.manifold_list = args.test_manifold_list
        args.manifold_list_threshold = args.test_manifold_list_threshold
        args.manifold_list_target_ratio = args.test_manifold_list_target_ratio

    # For each context size
    for ctx_size in context_sizes_list:
        context_size = ctx_size
        data_cache_dir = DATA_CONFIG['data_cache_dir']
        test_seed_list = list(range(test_seed, test_seed + test_samples))
        
        # Initialize accumulator for average calculation
        total_icl_acc = 0.0
        
        # For each test sample (simulate epochs for PE similarity testing)
        for idx, epoch in enumerate(test_seed_list):
            # Convert to epoch-like numbering for PE similarity testing
            simulated_epoch = train_epoch
            # Get or generate data
            raw_data, real_lap, labels_tensor, real_adj, labeled_indices, context_indices, query_indices, real_ev = get_or_generate(
                epoch=epoch,
                batch_size=batch_size,
                n_samples=n_samples,
                scale_rbf=scale_rbf,
                k_nn=6,
                device=device,
                label_percent=label_percent,
                context_size=args.context_size,
                k_feat=k_feat,
                data_dir=data_cache_dir,
                force=force,
                data_type=args.data_type,
                add_noises=args.add_noises,
                args=args
            )
            
            if (random.random() > 0.5):
                labels_tensor = 1 - labels_tensor
            sample_ctx = ctx_size
            n_labeled = int(n_samples * label_percent / 100)
            labeled_indices = torch.stack([torch.randperm(n_samples)[:n_labeled] for _ in range(batch_size)], dim=0).to(device)
            context_indices = torch.stack([torch.randperm(n_labeled)[:sample_ctx] for _ in range(batch_size)], dim=0).to(device)
            all_indices = torch.arange(n_labeled).expand(batch_size, n_labeled).to(device)
            mask = torch.zeros(batch_size, n_labeled, dtype=torch.bool).to(device)

            for i in range(batch_size):
                mask[i].scatter_(0, context_indices[i], True)
            
            query_indices = all_indices[~mask].view(batch_size, n_labeled - sample_ctx).to(device)

            real_ev = real_ev.to(device)
            real_lap = real_lap.to(device)
            raw_data = raw_data.to(device)
            
            # Apply noise
            add_noise_type_list = ['gaussian', 'uniform', 'adaptive', 'salt_pepper', 'dropout', 'correlated', 'outlier', 'mixed']
            noise_config = {
            'type': 'segmented',
            'segments': [
                {'range': [0, 50], 'config': {'type': 'progressive', 'start_level':2.5 * factor, 'end_level': 5* factor}},
                {'range': [50, 100], 'config': {'type': 'progressive', 'start_level':7.5 * factor, 'end_level': 10* factor}}
                ]
            }
            if epoch == 0:
                print(noise_config)
            
            raw_data = add_smart_noise(raw_data, noise_config, device)
            raw_data = raw_data.to(device)
            # raw_data = raw_data * 0
            
            # Evaluation mode
            model.eval()
            with torch.no_grad():
                # Forward pass based on test mode
                if (test_mode == -1):
                    Z_lap_out, Z_pe_out = model.forward(raw_data)
                elif (test_mode == 0):
                    icl_weight = 1
                    pe_weight = 1
                    lap_weight = 1
                    Z_lap_out, Z_pe_out = model.forward(raw_data)
                elif test_mode == 1:
                    icl_weight=1
                    pe_weight=1
                    lap_weight=0
                    Z_lap_out, Z_pe_out = model.forward(raw_data,real_lap =real_lap,real_adj=real_adj)
                elif(test_mode == 2):
                    icl_weight = 1
                    pe_weight = 1
                    lap_weight = 0
                    Z_lap_out, Z_pe_out = model.forward(raw_data, real_lap=real_lap)
                elif(test_mode == 3):
                    icl_weight = 1
                    pe_weight = 0
                    lap_weight = 0
                    Z_lap_out, Z_pe_out = model.forward(raw_data, real_ev=real_ev)
                elif(test_mode == 4):
                    icl_weight = 0
                    pe_weight = 1
                    lap_weight = 1
                    Z_lap_out, Z_pe_out = model.forward(raw_data)
                elif(test_mode == 5):
                    icl_weight = 1
                    pe_weight = 1
                    lap_weight = 0
                    Z_lap_out, Z_pe_out = model.forward(raw_data, real_lap=real_lap)
                

                if(test_mode==6):
                    lap_loss = torch.tensor(0.0)
                    pe_loss = torch.tensor(0.0)
                    original_labels = labels_tensor
                    
                    underlying_model = model.module if hasattr(model, 'module') else model
        
                    # Run ICL step to get accuracy
                    icl_total_loss, context_loss, icl_query_loss, icl_query_acc, _ = underlying_model.icl_tf.train_step(
                        pe_features=raw_data,
                        labels=original_labels,
                        labeled_indices=labeled_indices,
                        context_indices=context_indices,
                        query_indices=query_indices
                    )
                    total_loss = (lap_weight * lap_loss + pe_weight * pe_loss + icl_weight * icl_query_loss)
                    
                    # For test_mode=6, use raw data as PE features for testing
                    if test_pe_classifiers:
                        pe_features_for_test = raw_data
                else:
                    # Extract predicted Laplacian and eigenvectors
                    if hasattr(model, 'module'):
                        model_dim = model.module.model_dim
                    else:
                        model_dim = model.model_dim

                    # Extract predicted Laplacian and eigenvectors
                    pred_lap = Z_lap_out[:, :, model_dim:model_dim + n_samples]
                    pred_ev = Z_pe_out[:, :, -k_feat:]
                    pred_ev_norm = pred_ev / (torch.norm(pred_ev, p=2, dim=2, keepdim=True) + 1e-8)
                    
                    # Calculate losses
                    lap_loss = torch.mean(torch.sqrt(torch.sum((pred_lap - real_lap) ** 2, dim=[1,2]) + 1e-8))
                    real_ev_norm = real_ev / (torch.norm(real_ev, p=2, dim=2, keepdim=True) + 1e-8)
                    diff_pos = torch.norm(pred_ev_norm - real_ev_norm, p=2, dim=2) ** 2
                    diff_neg = torch.norm(-pred_ev_norm - real_ev_norm, p=2, dim=2) ** 2
                    pe_loss = torch.mean(torch.min(diff_pos, diff_neg))

                    original_labels = labels_tensor
                    
                    # Choose PE features based on test_mode
                    if test_mode == 3:
                        pe_features_for_test = real_ev_norm
                    else:
                        pe_features_for_test = pred_ev_norm
                    
                    underlying_model = model.module if hasattr(model, 'module') else model
                    
                    # Run ICL step to get accuracy
                    icl_total_loss, context_loss, icl_query_loss, icl_query_acc, _ = underlying_model.icl_tf.train_step(
                        pe_features=pe_features_for_test,
                        labels=original_labels,
                        labeled_indices=labeled_indices,
                        context_indices=context_indices,
                        query_indices=query_indices
                    )
                    
                    # Compute total loss
                    total_loss = (lap_weight * lap_loss + pe_weight * pe_loss + icl_weight * icl_query_loss)

                # PE Cosine Similarity Analysis every 10 epochs (now triggered every iteration)
                if ctx_size in [5,10,20]:  # Always run for these context sizes
                    epoch_key = str(simulated_epoch)  # Use simulated epoch for consistent numbering
                    
                    # Initialize epoch data if it doesn't exist, or overwrite if it exists
                    if epoch_key not in comprehensive_logs['epochs']:
                        comprehensive_logs['epochs'][epoch_key] = {}
                    
                    # Initialize context size data for this epoch (overwrite existing)
                    ctx_key = f"context_{ctx_size}"
                    comprehensive_logs['epochs'][epoch_key][ctx_key] = {}
                    
                    print(f"\n=== PE Similarity Analysis for Epoch {simulated_epoch}, Context {ctx_size} ===")
                    
                    epoch_ctx_data = {
                        'pred_pe_similarity': {},
                        'true_pe_similarity': {},
                        'raw_similarity': {},
                        'training_metrics': {}
                    }
                    
                    # Test Predicted PE Cosine Similarity
                    print(f"\n--- Testing Predicted PE Cosine Similarity at Epoch {epoch} ---")
                    num_test_batches = min(3, batch_size)
                    pred_pe_results = []
                    
                    for test_batch_idx in range(num_test_batches):
                        batch_labeled_idx = labeled_indices[test_batch_idx]
                        if test_mode != 6:
                            batch_pe = pred_ev_norm[test_batch_idx][batch_labeled_idx]
                        else:
                            batch_pe = raw_data[test_batch_idx][batch_labeled_idx]
                        batch_labels = labels_tensor[test_batch_idx][batch_labeled_idx]
                        
                        pe_result = compute_pe_class_cosine_similarity(batch_pe, batch_labels)
                        pred_pe_results.append(pe_result)
                        
                        # print(f"  Batch {test_batch_idx}:")
                        # print(f"    类内平均相似度: {pe_result['intra_class_mean']:.4f}")
                        # print(f"    类间平均相似度: {pe_result['inter_class_mean']:.4f}")
                        # print(f"    分离度分数: {pe_result['separation_score']:.4f}")
                    
                    if pred_pe_results:
                        avg_intra = np.mean([r['intra_class_mean'] for r in pred_pe_results])
                        avg_inter = np.mean([r['inter_class_mean'] for r in pred_pe_results])
                        avg_separation = np.mean([r['separation_score'] for r in pred_pe_results])
                        
                        epoch_ctx_data['pred_pe_similarity'] = {
                            'intra_class_mean': float(avg_intra),
                            'inter_class_mean': float(avg_inter),
                            'separation_score': float(avg_separation),
                            'individual_results': [
                                {
                                    'intra_class_mean': float(r['intra_class_mean']),
                                    'inter_class_mean': float(r['inter_class_mean']),
                                    'separation_score': float(r['separation_score'])
                                } for r in pred_pe_results
                            ]
                        }
                        
                        print(f"  平均结果:")
                        print(f"    类内平均相似度: {avg_intra:.4f}")
                        print(f"    类间平均相似度: {avg_inter:.4f}")
                        print(f"    分离度分数: {avg_separation:.4f}")

                    print('---------------------------------------------------------------------------')
                    
                    # Test True PE Cosine Similarity
                    if test_mode != 6:
                        print(f"\n--- Testing True PE Cosine Similarity at Epoch {epoch} ---")
                        true_pe_results = []
                        
                        for test_batch_idx in range(num_test_batches):
                            batch_labeled_idx = labeled_indices[test_batch_idx]
                            batch_pe = real_ev_norm[test_batch_idx][batch_labeled_idx]
                            batch_labels = labels_tensor[test_batch_idx][batch_labeled_idx]
                            
                            pe_result = compute_pe_class_cosine_similarity(batch_pe, batch_labels)
                            true_pe_results.append(pe_result)
                            
                            print(f"  Batch {test_batch_idx}:")
                            print(f"    类内平均相似度: {pe_result['intra_class_mean']:.4f}")
                            print(f"    类间平均相似度: {pe_result['inter_class_mean']:.4f}")
                            print(f"    分离度分数: {pe_result['separation_score']:.4f}")
                        
                        if true_pe_results:
                            avg_intra = np.mean([r['intra_class_mean'] for r in true_pe_results])
                            avg_inter = np.mean([r['inter_class_mean'] for r in true_pe_results])
                            avg_separation = np.mean([r['separation_score'] for r in true_pe_results])
                            
                            epoch_ctx_data['true_pe_similarity'] = {
                                'intra_class_mean': float(avg_intra),
                                'inter_class_mean': float(avg_inter),
                                'separation_score': float(avg_separation),
                                'individual_results': [
                                    {
                                        'intra_class_mean': float(r['intra_class_mean']),
                                        'inter_class_mean': float(r['inter_class_mean']),
                                        'separation_score': float(r['separation_score'])
                                    } for r in true_pe_results
                                ]
                            }
                            
                            print(f"  平均结果:")
                            print(f"    类内平均相似度: {avg_intra:.4f}")
                            print(f"    类间平均相似度: {avg_inter:.4f}")
                            print(f"    分离度分数: {avg_separation:.4f}")

                    print('---------------------------------------------------------------------------')
                    
                    # Test Raw Data Cosine Similarity
                    print(f"\n--- Testing Raw Cosine Similarity at Epoch {epoch} ---")
                    raw_pe_results = []
                    
                    for test_batch_idx in range(num_test_batches):
                        batch_labeled_idx = labeled_indices[test_batch_idx]
                        batch_pe = raw_data[test_batch_idx][batch_labeled_idx]
                        batch_labels = labels_tensor[test_batch_idx][batch_labeled_idx]
                        
                        pe_result = compute_pe_class_cosine_similarity(batch_pe, batch_labels)
                        raw_pe_results.append(pe_result)
                        
                        print(f"  Batch {test_batch_idx}:")
                        print(f"    类内平均相似度: {pe_result['intra_class_mean']:.4f}")
                        print(f"    类间平均相似度: {pe_result['inter_class_mean']:.4f}")
                        print(f"    分离度分数: {pe_result['separation_score']:.4f}")
                    
                    if raw_pe_results:
                        avg_intra = np.mean([r['intra_class_mean'] for r in raw_pe_results])
                        avg_inter = np.mean([r['inter_class_mean'] for r in raw_pe_results])
                        avg_separation = np.mean([r['separation_score'] for r in raw_pe_results])
                        
                        epoch_ctx_data['raw_similarity'] = {
                            'intra_class_mean': float(avg_intra),
                            'inter_class_mean': float(avg_inter),
                            'separation_score': float(avg_separation),
                            'individual_results': [
                                {
                                    'intra_class_mean': float(r['intra_class_mean']),
                                    'inter_class_mean': float(r['inter_class_mean']),
                                    'separation_score': float(r['separation_score'])
                                } for r in raw_pe_results
                            ]
                        }
                        
                        print(f"  平均结果:")
                        print(f"    类内平均相似度: {avg_intra:.4f}")
                        print(f"    类间平均相似度: {avg_inter:.4f}")
                        print(f"    分离度分数: {avg_separation:.4f}")
                    
                    # Add current training metrics
                    epoch_ctx_data['training_metrics'] = {
                        'total_loss': float(total_loss.item()),
                        'lap_loss': float(lap_loss.item()),
                        'pe_loss': float(pe_loss.item()),
                        'icl_loss': float(icl_query_loss.item()),
                        'icl_acc': float(icl_query_acc.item())
                    }
                    
                    # Update the comprehensive logs for this epoch and context
                    comprehensive_logs['epochs'][epoch_key][ctx_key] = epoch_ctx_data
                    
                    # Save after each epoch update
                    try:
                        with open(json_filepath, 'w') as f:
                            json.dump(comprehensive_logs, f, indent=2)
                        print(f"Updated results saved for epoch {epoch}, context {ctx_size}")
                    except Exception as e:
                        print(f"Failed to save epoch {epoch} results: {str(e)}")


                # Test model PE features performance (existing code)
                if test_pe_classifiers and test_mode != 6:
                    print(f"\n--- Testing Model PE Features Performance (Context {ctx_size}) ---")
                    
                    num_batches_to_test = min(pe_test_batches, batch_size)
                    batch_pe_results = {'knn': [], 'linear': [], 'mlp': []}
                    
                    for test_batch_idx in range(num_batches_to_test):
                        batch_results = test_pe_features_on_batch(
                            pe_features_for_test, 
                            original_labels,
                            labeled_indices,
                            context_indices,
                            query_indices,
                            batch_idx=test_batch_idx,
                            device=device,
                            k_neighbors=pe_k_neighbors
                        )
                        
                        for classifier in ['knn', 'linear', 'mlp']:
                            batch_pe_results[classifier].append(batch_results[classifier])
                        
                        print(f"  Batch {test_batch_idx}: KNN={batch_results['knn']:.3f}, "
                              f"Linear={batch_results['linear']:.3f}, MLP={batch_results['mlp']:.3f}")
                    
                    for classifier in ['knn', 'linear', 'mlp']:
                        avg_acc = np.mean(batch_pe_results[classifier])
                        pe_classifier_results[ctx_size][classifier].append(avg_acc)
                    
                    print(f"  Average: KNN={np.mean(batch_pe_results['knn']):.3f}, "
                          f"Linear={np.mean(batch_pe_results['linear']):.3f}, "
                          f"MLP={np.mean(batch_pe_results['mlp']):.3f}")

            # Collect ICL accuracy results
            results[ctx_size]['icl_accs'].append(icl_query_acc.item())
            results[ctx_size]['icl_losses'].append(icl_query_loss.item())
            
            # Accumulate for average calculation
            total_icl_acc += icl_query_acc.item()
            
            # Log metrics
            losses_over_time.append(total_loss.item())
            lap_losses_log.append(lap_loss.item())
            pe_losses_log.append(pe_loss.item())
            icl_losses_log.append(icl_query_loss.item())
            icl_acc_log.append(icl_query_acc.item())
        
        # Calculate and print average accuracy for this context size
        avg_icl_acc = total_icl_acc / len(test_seed_list)

    # Final summary of all results
    print("\n===== SUMMARY OF RESULTS =====")
    final_summary = {}
    
    for ctx_size in context_sizes_list:
        # Calculate average and standard deviation
        avg_icl = sum(results[ctx_size]['icl_accs']) / len(results[ctx_size]['icl_accs'])
        std_icl = (sum((x - avg_icl) ** 2 for x in results[ctx_size]['icl_accs']) / len(results[ctx_size]['icl_accs'])) ** 0.5
        
        # Store in final summary
        final_summary[f'context_{ctx_size}'] = {
            'icl_acc_mean': float(avg_icl),
            'icl_acc_std': float(std_icl),
            'icl_accs': [float(x) for x in results[ctx_size]['icl_accs']],
            'icl_losses': [float(x) for x in results[ctx_size]['icl_losses']]
        }
        
        # Print the summary with standard deviation
        print(f"Context {ctx_size}: ICL: {avg_icl:.3f}±{std_icl:.3f}")

        # Print model PE classifier results
        if test_pe_classifiers:
            pe_ctx_results = pe_classifier_results[ctx_size]
            if any(pe_ctx_results[clf] for clf in ['knn', 'linear', 'mlp']):
                print(f"            Model PE Classifiers:")
                pe_summary = {}
                for classifier in ['knn', 'linear', 'mlp']:
                    if pe_ctx_results[classifier]:
                        avg_pe = np.mean(pe_ctx_results[classifier])
                        std_pe = np.std(pe_ctx_results[classifier])
                        pe_summary[classifier] = {
                            'mean': float(avg_pe),
                            'std': float(std_pe),
                            'values': [float(x) for x in pe_ctx_results[classifier]]
                        }
                        print(f"              {classifier.upper()}: {avg_pe:.3f}±{std_pe:.3f}")
                
                final_summary[f'context_{ctx_size}']['pe_classifiers'] = pe_summary

        # Print VGG-PE classifier results
        if test_vgg_pe_classifiers:
            vgg_pe_ctx_results = vgg_pe_classifier_results[ctx_size]
            if any(vgg_pe_ctx_results[method] for method in ['vgg_knn', 'vgg_linear', 'pe_knn', 'pe_linear', 'pe_mlp']):
                print(f"            VGG-PE Classifiers:")
                vgg_pe_summary = {}
                for method in ['vgg_knn', 'vgg_linear', 'pe_knn', 'pe_linear', 'pe_mlp']:
                    if vgg_pe_ctx_results[method]:
                        avg_acc = np.mean(vgg_pe_ctx_results[method])
                        std_acc = np.std(vgg_pe_ctx_results[method])
                        vgg_pe_summary[method] = {
                            'mean': float(avg_acc),
                            'std': float(std_acc),
                            'values': [float(x) for x in vgg_pe_ctx_results[method]]
                        }
                        print(f"              {method.upper().replace('_', '-')}: {avg_acc:.3f}±{std_acc:.3f}")
                
                final_summary[f'context_{ctx_size}']['vgg_pe_classifiers'] = vgg_pe_summary

    # Store final summary in comprehensive logs (update instead of replace)
    comprehensive_logs['final_summary'] = final_summary
    
    # Final save of comprehensive results to JSON file
    try:
        with open(json_filepath, 'w') as f:
            json.dump(comprehensive_logs, f, indent=2)
        print(f"\n✅ Final comprehensive results saved to: {json_filepath}")
        
        # Print summary of what was saved
        num_epochs = len(comprehensive_logs['epochs'])
        total_contexts = sum(len(epoch_data) for epoch_data in comprehensive_logs['epochs'].values())
        print(f"📊 Total epochs saved: {num_epochs}")
        print(f"📊 Total epoch-context combinations: {total_contexts}")
        print(f"📊 Final summary contexts: {len(final_summary)}")
        
    except Exception as e:
        print(f"❌ Failed to save final results: {str(e)}")

    # Restore original data_type and manifold list
    args.data_type = original_data_type
    args.manifold_list = original_manifold_list
    args.manifold_list_threshold = original_manifold_threshold
    args.manifold_list_target_ratio = original_target_ratio

    # Return the model and collected metrics
    return model, {
        'total_loss': losses_over_time,
        'lap_loss': lap_losses_log,
        'pe_loss': pe_losses_log,
        'icl_loss': icl_losses_log,
        'icl_acc': icl_acc_log,
        'context_sizes': context_sizes_list,
        'results': results,
        'pe_classifier_results': pe_classifier_results,
        'vgg_pe_classifier_results': vgg_pe_classifier_results,
        'comprehensive_logs': comprehensive_logs  # Include the comprehensive logs in return
    }

def compute_pe_class_cosine_similarity(pe_features, labels):
    """
    计算PE特征的类内和类间cosine similarity
    
    Args:
        pe_features: PE特征 [n_samples, feature_dim]
        labels: 标签 [n_samples]
    
    Returns:
        dict: 包含类内外相似度指标
    """
    # 归一化PE特征
    pe_norm = F.normalize(pe_features, p=2, dim=-1)
    # import pdb
    # pdb.set_trace()
    # print(pe_features[0:10])
    # print(labels[0:10])
    # 计算cosine similarity矩阵
    sim_matrix = torch.mm(pe_norm, pe_norm.t())
    
    # 获取类内和类间相似度
    intra_class_sims = []
    inter_class_sims = []
    
    n_samples = len(labels)
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            sim_value = sim_matrix[i, j].item()
            
            if labels[i] == labels[j]:
                intra_class_sims.append(sim_value)
            else:
                inter_class_sims.append(sim_value)
    
    # 计算统计指标
    result = {}
    
    if intra_class_sims:
        result['intra_class_mean'] = np.mean(intra_class_sims)
        result['intra_class_std'] = np.std(intra_class_sims)
    else:
        result['intra_class_mean'] = 0.0
        result['intra_class_std'] = 0.0
    
    if inter_class_sims:
        result['inter_class_mean'] = np.mean(inter_class_sims)
        result['inter_class_std'] = np.std(inter_class_sims)
    else:
        result['inter_class_mean'] = 0.0
        result['inter_class_std'] = 0.0
    
    # 分离度分数 (类内相似度 - 类间相似度，越高越好)
    result['separation_score'] = result['intra_class_mean'] - result['inter_class_mean']
    
    return result

    
def get_save_path(args,test_mode,suffix=None):
    # 从args中提取需要的参数
    # test_mode = args.test_mode
    lap_weight = args.lap_weight
    pe_weight = args.pe_weight
    icl_weight = args.icl_weight
    n_epochs = args.n_epochs
    n_layer_icl = args.n_layer_icl
    use_ff = args.use_ff
    data_type = args.data_type
    
    # 构建基础保存路径
    save_path = args.model_path + '_'+str(test_mode)+ '_' +str(lap_weight)+ '_' +str(pe_weight)+ '_' +str(icl_weight)+ '_' +str(n_epochs)+ '_' +str(n_layer_icl)+ '_' +str(use_ff) +'_'+ str(data_type)+'_' + str(args.kernel)+'_'+str('finetune')
    
    # 如果添加了噪声，则在路径中包含噪声参数
    if (args.add_noises > 0):
        save_path = save_path + str(args.add_noises)
    if (args.use_cf):
        save_path = save_path + str(args.use_cf)
    if (args.faster_test):
        pass
        # save_path = save_path + str(args.kernel)
    # adasdas
    if (suffix!=None):
        save_path = save_path + '_suffix_' + suffix
    elif args.suffix:
        suffix = args.suffix
        save_path = save_path + '_suffix_' + suffix
    if (args.batch_size!=450):
        save_path = save_path +'_batch_size_'+ str(args.batch_size)

    if (args.efficient_suffix):
        save_path = MODEL_PATHS["end_to_end_model"] + '_suffix_' + suffix
    return save_path




def main():
    parser = argparse.ArgumentParser(description="Train End-to-End Spectral Learning Model")
    
    # 🔑 新增VGG层级相关参数
    parser.add_argument("--vgg_level", type=int, default=29,
                        choices=[3, 8, 15, 22, 29],
                        help="VGG layer level to extract features from (default: 29)")
    parser.add_argument("--vgg_channels", type=int, default=None,
                        help="Expected VGG feature channels (auto-determined from level if not specified)")
    parser.add_argument("--factor", type=float, default=0,
                        help="VGG layer level to extract features from (default: 29)")
    parser.add_argument("--dataset_size", type=int, default=300,
                        help="VGG layer level to extract features from (default: 29)")

    parser.add_argument("--test_pe_classifiers", action="store_true", 
                        help="Test PE features with KNN, Linear, and MLP classifiers")
    parser.add_argument("--pe_test_batches", type=int, default=3,
                        help="Number of batches to test for PE classifier performance (default: 3)")
    parser.add_argument("--pe_k_neighbors", type=int, default=5,
                        help="Number of neighbors for KNN classifier in PE testing (default: 5)")

    # 添加與預訓練相關的命令行參數
    parser.add_argument("--run_stage1_pretrain", action="store_true", help="Run pretraining stage 1 (PE+ICL pretrain)")
    parser.add_argument("--force_run_stage1_pretrain", action="store_true", help="Force run pretraining stage 1 even if model exists")
    parser.add_argument("--stage1_pretrain_test", action="store_true", help="Run test after stage 1 pretraining")

    parser.add_argument("--run_stage3_pretrain", action="store_true", help="Run pretraining stage 3 (ICL only)")
    parser.add_argument("--force_run_stage3_pretrain", action="store_true", help="Force run pretraining stage 3 even if model exists")
    parser.add_argument("--stage3_pretrain_test", action="store_true", help="Run test after stage 3 pretraining")

    # 預訓練的配置參數
    parser.add_argument("--stage1_pretrain_manifold_list", type=str, default=None,
                        help="Comma-separated list of manifold types for stage 1 pretraining")
    parser.add_argument("--stage1_pretrain_manifold_threshold", type=str, default=None,
                        help="Comma-separated thresholds for stage 1 pretraining manifolds")
    parser.add_argument("--stage1_pretrain_manifold_target_ratio", type=str, default='',
                        help="Comma-separated target ratios for stage 1 pretraining manifolds")

    parser.add_argument("--stage3_pretrain_manifold_list", type=str, default=None,
                        help="Comma-separated list of manifold types for stage 3 pretraining")
    parser.add_argument("--stage3_pretrain_manifold_threshold", type=str, default=None,
                        help="Comma-separated thresholds for stage 3 pretraining manifolds")
    parser.add_argument("--stage3_pretrain_manifold_target_ratio", type=str, default='',
                        help="Comma-separated target ratios for stage 3 pretraining manifolds")

    # 預訓練的學習參數
    parser.add_argument("--stage1_pretrain_lr", type=float, default=0.01, 
                        help="Learning rate for stage 1 pretraining")
    parser.add_argument("--stage1_pretrain_epochs", type=int, default=100, 
                        help="Number of epochs for stage 1 pretraining")
    parser.add_argument("--stage1_pretrain_test_mode", type=int, default=5, 
                        help="Test mode for stage 1 pretraining")

    parser.add_argument("--stage3_pretrain_lr", type=float, default=0.0002, 
                        help="Learning rate for stage 3 pretraining")
    parser.add_argument("--stage3_pretrain_epochs", type=int, default=100, 
                        help="Number of epochs for stage 3 pretraining")
    parser.add_argument("--run_stage3_pretrain_optimizer_type", type=int, default=-1, 
                        help="Optimizer type for stage 3 pretraining")




    # 預訓練模型的路徑
    parser.add_argument("--pretrain_model_suffix", type=str, default='pretrain', 
                        help="Suffix for pretrained model files")

    parser.add_argument("--image_dir", type=str, 
                        default="/hpc/group/chenglab/zl310/spring2025_projects/InterpStableDiffusion/results/interp_res_swissroll",
                        help="Directory containing prompt folders with images")
    parser.add_argument("--downsample_size", type=int, default=32,
                        help="Size to downsample images to (e.g., 32 for 32x32)")
    parser.add_argument("--scale_factor", type=float, default=1.0,
                        help="Factor to scale pixel distance values")
    parser.add_argument("--image_scale", type=float, default=None,
                        help="Special scaling factor for image pixel distances in attention mechanism")
    parser.add_argument("--pixel_scale_factor", type=float, default=1.0,
                        help="Factor to scale pixel distance values")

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
    parser.add_argument("--raw_dim", type=int, default=DATA_CONFIG["raw_dim"], 
                        help="Dimension of raw input data")
    parser.add_argument("--test_samples", type=int, default=1, 
                        help="Dimension of raw input data")
    # test_samples
    # Laplacian model parameters
    parser.add_argument("--lap_n_layer", type=int, default=END_TO_END_CONFIG["n_layer_lap"], 
                        help="Number of Laplacian transformer layers")
    parser.add_argument("--lap_n_head", type=int, default=END_TO_END_CONFIG["n_head_lap"], 
                        help="Number of Laplacian transformer attention heads")
    parser.add_argument("--lap_var", type=float, default=LAP_MODEL_CONFIG["var"], 
                        help="Variance for Laplacian transformer initialization")
    
    # PE model parameters
    parser.add_argument("--pe_n_layer", type=int, default=END_TO_END_CONFIG["n_layer_pe"], 
                        help="Number of PE transformer layers")
    parser.add_argument("--pe_n_head", type=int, default=END_TO_END_CONFIG["n_head_pe"], 
                        help="Number of PE transformer attention heads")
    parser.add_argument("--pe_var", type=float, default=PE_MODEL_CONFIG["var"], 
                        help="Variance for PE transformer initialization")
    parser.add_argument("--k_feat", type=int, default=PE_MODEL_CONFIG["k_feat"], 
                        help="Number of eigenvector features")
    
    # ICL parameters
    parser.add_argument("--n_layer_icl", type=int, default=END_TO_END_CONFIG["n_layer_icl"], 
                        help="Number of ICL transformer layers")
    parser.add_argument("--kernel", type=str, default=END_TO_END_CONFIG["kernel"], 
                        choices=["linear", "rbf", "exp", "softmax"],
                        help="Kernel type for ICL")
    parser.add_argument("--label_percent", type=int, default=END_TO_END_CONFIG["label_percent"], 
                        help="Percentage of labeled nodes")
    parser.add_argument("--context_size", type=int, default=END_TO_END_CONFIG["context_size"], 
                        help="Number of context nodes")
    parser.add_argument("--train_context_size", type=int, default=END_TO_END_CONFIG["context_size"], 
                        help="Number of context nodes")
    parser.add_argument("--test_context_size", type=int, default=END_TO_END_CONFIG["context_size"], 
                        help="Number of context nodes")

    # Training parameters
    parser.add_argument("--lr", type=float, default=END_TO_END_CONFIG["lr"], 
                        help="Learning rate")
    parser.add_argument("--n_epochs", type=int, default=END_TO_END_CONFIG["max_iters"], 
                        help="Number of training epochs")
    parser.add_argument("--fine_tune_n_epochs", type=int, default=3001, 
                        help="Number of training epochs")
    parser.add_argument("--slurm_id", type=int, default=END_TO_END_CONFIG["max_iters"], 
                        help="Number of training epochs")
    parser.add_argument("--slurm_tasks", type=int, default=1000, 
                        help="Number of training epochs")
    # Loss weights
    parser.add_argument("--lap_weight", type=float, default=END_TO_END_CONFIG["lap_weight"], 
                        help="Weight for Laplacian loss")
    parser.add_argument("--pe_weight", type=float, default=END_TO_END_CONFIG["pe_weight"], 
                        help="Weight for PE loss")
    parser.add_argument("--icl_weight", type=float, default=END_TO_END_CONFIG["icl_weight"], 
                        help="Weight for ICL loss")
    
    parser.add_argument("--fine_tune_lap_weight", type=float, default=END_TO_END_CONFIG["lap_weight"], 
                        help="Weight for Laplacian loss")
    parser.add_argument("--fine_tune_pe_weight", type=float, default=END_TO_END_CONFIG["pe_weight"], 
                        help="Weight for PE loss")
    parser.add_argument("--fine_tune_icl_weight", type=float, default=END_TO_END_CONFIG["icl_weight"], 
                        help="Weight for ICL loss")

    # Test mode
    parser.add_argument("--test_mode", type=int, default=0, 
                        help="Test mode (see config.TEST_MODES for details)")
    
    # File paths
    parser.add_argument("--model_path", type=str, default=MODEL_PATHS["end_to_end_model"], 
                        help="Path to save/load the model")
    parser.add_argument("--pretrain_model_path", type=str, default=MODEL_PATHS["end_to_end_model"], 
                        help="Path to save/load the model")
    parser.add_argument("--log_dir", type=str, default=RESULTS_PATHS["log_dir"], 
                        help="Directory to save logs")
    parser.add_argument("--figure_dir", type=str, default=RESULTS_PATHS["figure_dir"], 
                        help="Directory to save figures")
    parser.add_argument("--cache_dir", type=str, default=RESULTS_PATHS["cache_dir"], 
                        help="Directory to cache test data")
    
    parser.add_argument("--load_pretrain_model", type=int, default=-1, 
                        help="Number of Laplacian transformer layers")
    parser.add_argument("--icl_type", type=int, default=0, 
                        help="Number of Laplacian transformer layers")
    parser.add_argument("--data_type", type=str, default='swiss_roll', 
                        help="Swiss Roll")
    parser.add_argument("--test_data_type", type=str, default='swiss_roll', 
                        help="Swiss Roll")
    parser.add_argument("--suffix", type=str, default='', 
                        help="Swiss Roll")
    parser.add_argument("--figure_suffix", type=str, default='', 
                        help="Swiss Roll")
    parser.add_argument("--add_noises", type=float, default=0, 
                        help="Weight for ICL loss")

    # Action flags
    parser.add_argument("--load_model", action="store_true", help="Load saved model instead of training")
    parser.add_argument("--skip_test", action="store_true", help="Skip testing phase")
    parser.add_argument("--skip_plot", action="store_true", help="Skip plotting results")
    parser.add_argument("--data_generation", action="store_true", help="Skip plotting results")
    parser.add_argument("--use_ff", action="store_true", help="Skip plotting results")
    parser.add_argument("--use_cf", action="store_true", help="Skip plotting results")
    parser.add_argument("--faster_test", action="store_true", help="Skip plotting results")
    parser.add_argument("--grid_test", action="store_true", help="Skip plotting results")
    parser.add_argument("--grid_test_new", action="store_true", help="Skip plotting results")
    parser.add_argument("--grid_test_new_2", action="store_true", help="Skip plotting results")
    parser.add_argument("--grid_test_new_2_with_id", action="store_true", help="Skip plotting results")
    
    parser.add_argument("--grid_test_new_ood", action="store_true", help="Skip plotting results")
    parser.add_argument("--grid_test_new_n_layers", action="store_true", help="Skip plotting results")
    parser.add_argument("--grid_test_new_mode_compare", action="store_true", help="Skip plotting results")
    parser.add_argument("--grid_test_new_paper", action="store_true", help="Skip plotting results")
    parser.add_argument("--grid_test_new_rkhs", action="store_true", help="Skip plotting results")
    parser.add_argument("--grid_test_all_test_type", action="store_true", help="Skip plotting results")
    parser.add_argument("--debug", action="store_true", help="Skip plotting results")
    parser.add_argument("--load_layer1_model", action="store_true", help="Skip plotting results")
    parser.add_argument("--train_layer1_model", action="store_true", help="Skip plotting results")
    parser.add_argument("--add_seed_suffix_data", action="store_true", help="Skip plotting results")
    parser.add_argument("--efficient_suffix", action="store_true", help="Skip plotting results")
    parser.add_argument("--correct_adj", type=bool, default=None, 
                        help="Maximum cylinder height (default: 1.0)")

    # Add new parameters for specifying manifold lists for different stages
    parser.add_argument("--stage1_manifold_list", type=str, default=None,
                        help="Comma-separated list of manifold types for stage 1 training (e.g., sphere,swiss_roll,cone)")
    parser.add_argument("--stage3_manifold_list", type=str, default=None,
                        help="Comma-separated list of manifold types for stage 3 training (e.g., sphere,swiss_roll,cone)")

    # Optional threshold parameters (will use defaults if not specified)
    parser.add_argument("--stage1_manifold_threshold", type=str, default=None,
                        help="Optional: Comma-separated thresholds for stage 1 manifolds (use default if not specified)")
    parser.add_argument("--stage3_manifold_threshold", type=str, default=None,
                        help="Optional: Comma-separated thresholds for stage 3 manifolds (use default if not specified)")

    # Optional target ratio parameters
    parser.add_argument("--stage1_manifold_target_ratio", type=str, default='',
                        help="Optional: Comma-separated target ratios for stage 1 manifolds")
    parser.add_argument("--stage3_manifold_target_ratio", type=str, default='',
                        help="Optional: Comma-separated target ratios for stage 3 manifolds")

    # Add new parameters for specifying manifold lists for different stages
    parser.add_argument("--stage2_manifold_list", type=str, default=None,
                        help="Comma-separated list of manifold types for stage 1 training (e.g., sphere,swiss_roll,cone)")
    # Optional threshold parameters (will use defaults if not specified)
    parser.add_argument("--stage2_manifold_threshold", type=str, default=None,
                        help="Optional: Comma-separated thresholds for stage 1 manifolds (use default if not specified)")
    # Optional target ratio parameters
    parser.add_argument("--stage2_manifold_target_ratio", type=str, default='',
                        help="Optional: Comma-separated target ratios for stage 1 manifolds")

    ## stagetest

    # Add new parameters for the multi-stage training
    parser.add_argument("--run_stage1", action="store_true", help="Run training stage 1 (PE+ICL pretrain)")
    parser.add_argument("--force_run_stage1", action="store_true", help="Run training stage 1 (PE+ICL pretrain)")
    parser.add_argument("--force_run_stage2", action="store_true", help="Run training stage 1 (PE+ICL pretrain)")
    parser.add_argument("--force_run_stage3", action="store_true", help="Run training stage 1 (PE+ICL pretrain)")
    parser.add_argument("--grid_test_model_seeds", action="store_true", help="Run training stage 1 (PE+ICL pretrain)")
    parser.add_argument("--force_run_stage1_pe_comparison", action="store_true", help="Run training stage 1 (PE+ICL pretrain)")
    
    parser.add_argument("--stage1_test", action="store_true", help="Run training stage 1 (PE+ICL pretrain)")
    parser.add_argument("--stage2_test", action="store_true", help="Run training stage 1 (PE+ICL pretrain)")
    
    parser.add_argument("--run_stage1_pe_comparison", action="store_true", help="Run training stage 1 (PE+ICL pretrain)")
    parser.add_argument("--run_stage2", action="store_true", help="Run training stage 2 (full model with weight decay)")
    parser.add_argument("--run_stage3", action="store_true", help="Run training stage 3 (ICL only)")
    
    parser.add_argument("--stage1_lr", type=float, default=0.01, 
                        help="Learning rate for stage 1 (PE+ICL pretrain)")
    parser.add_argument("--stage1_epochs", type=int, default=100, 
                        help="Number of epochs for stage 1")
    parser.add_argument("--stage1_test_mode", type=int, default=5, 
                        help="Test mode for stage 1 (5 for PE+ICL)")
    parser.add_argument("--stage2_test_mode", type=int, default=5, 
                        help="Test mode for stage 1 (5 for PE+ICL)")
    parser.add_argument("--stage2_lr", type=float, default=0.0005, 
                        help="Learning rate for stage 2 (full model with weight decay)")
    parser.add_argument("--stage2_epochs", type=int, default=150, 
                        help="Number of epochs for stage 2")
    parser.add_argument("--stage2_initial_lap_weight", type=float, default=1.0, 
                        help="Initial Laplacian weight for stage 2")
    parser.add_argument("--stage2_initial_pe_weight", type=float, default=1.0, 
                        help="Initial PE weight for stage 2")
    parser.add_argument("--stage2_final_lap_weight", type=float, default=0.1, 
                        help="Final Laplacian weight for stage 2 (after decay)")
    parser.add_argument("--stage2_final_pe_weight", type=float, default=0.1, 
                        help="Final PE weight for stage 2 (after decay)")
    
    parser.add_argument("--stage3_lr", type=float, default=0.0002, 
                        help="Learning rate for stage 3 (ICL only)")
    parser.add_argument("--stage3_epochs", type=int, default=100, 
                        help="Number of epochs for stage 3")
    parser.add_argument("--run_stage3_optimizer_type", type=int, default=-1, 
                        help="Number of epochs for stage 1")

    parser.add_argument("--fixed_cone_angle", type=float, default=None, 
                        help="Fixed cone angle in radians (default: None, meaning random angle)")
    parser.add_argument("--fixed_cone_angle_id", type=int, default=None, 
                        help="Fixed cone angle in radians (default: None, meaning random angle)")
    parser.add_argument("--run_cone_angle_experiments", action="store_true",
                        help="Run experiments with different fixed cone angles")
    parser.add_argument("--num_cone_angles", type=int, default=10,
                        help="Number of different cone angles to test (default: 5)")
    parser.add_argument("--min_cone_angle", type=float, default=None,
                        help="Minimum cone angle in radians (default: 0.1)")
    parser.add_argument("--max_cone_angle", type=float, default=None,  # close to pi/2
                        help="Maximum cone angle in radians (default: 1.4)")

    # Cylinder parameters for radius and height
    parser.add_argument("--min_cylinder_radius", type=float, default=None, 
                        help="Minimum cylinder radius (default: 1.0)")
    parser.add_argument("--max_cylinder_radius", type=float, default=None, 
                        help="Maximum cylinder radius (default: 1.0)")
    parser.add_argument("--min_cylinder_height", type=float, default=None, 
                        help="Minimum cylinder height (default: -1.0)")
    parser.add_argument("--max_cylinder_height", type=float, default=None, 
                        help="Maximum cylinder height (default: 1.0)")

    parser.add_argument("--manifold_list", type=str, default=None,
                    help="Comma-separated list of manifold types (e.g., sphere,swissroll,cone)")
    parser.add_argument("--manifold_list_threshold", type=str, default=None,
                    help="Comma-separated list of manifold types (e.g., sphere,swissroll,cone)")
    parser.add_argument("--manifold_list_target_ratio", type=str, default='',
                    help="Comma-separated list of manifold types (e.g., sphere,swissroll,cone)")
    parser.add_argument("--test_manifold_list", type=str, default=None,
                    help="Comma-separated list of manifold types (e.g., sphere,swissroll,cone)")
    parser.add_argument("--test_manifold_list_threshold", type=str, default=None,
                    help="Comma-separated list of manifold types (e.g., sphere,swissroll,cone)")
    parser.add_argument("--test_manifold_list_target_ratio", type=str, default='',
                    help="Comma-separated list of manifold types (e.g., sphere,swissroll,cone)")

    parser.add_argument("--prod_threshold", type=float, default=0.5, 
                        help="Maximum cylinder height (default: 1.0)")
    parser.add_argument("--geo_distances_thresshold", type=float, default=None, 
                        help="Maximum cylinder height (default: 1.0)")
    parser.add_argument("--target_ratio", type=float, default=None, 
                        help="Maximum cylinder height (default: 1.0)")
    parser.add_argument("--model_seed", type=int, default=0, 
                        help="Maximum cylinder height (default: 1.0)")


    ## image parameters
    # Additional argument parser options for ImageNet/CIFAR support
    # Add these to your existing parser in main()

    # Dataset type and configuration
    parser.add_argument("--dataset_type", type=str, default="folder", 
                        choices=["folder", "imagenet10", "imagenet100", "cifar10", "cifar100"],
                        help="Type of dataset to use: folder (original), imagenet, cifar10, or cifar100")

    # Feature extraction options
    parser.add_argument("--use_vgg_features", action="store_true",
                        help="Use VGG features instead of raw pixels for image representation")

    # Image augmentation options
    parser.add_argument("--image_noise_level", type=float, default=0.0,
                        help="Level of noise/augmentation to apply to images (0.0 = no noise)")
    parser.add_argument("--image_aug_type", type=str, default="pixel", choices=["pixel", "color"],
                        help="Type of image augmentation: 'pixel' for Gaussian noise, 'color' for color domain augmentation")

    # Embedding noise options
    parser.add_argument("--embedding_noise_level", type=float, default=0.0,
                        help="Level of Gaussian noise to apply to VGG embeddings (0.0 = no noise)")

    # Dataset paths (update the default image_dir argument)
    parser.add_argument("--dataset_path", type=str, default="/path/to/datasets",
                        help="Path to dataset directory (for ImageNet/CIFAR)")

    # Class sampling configuration
    parser.add_argument("--n_samples_per_class", type=int, default=50,
                        help="Number of samples per class for ImageNet/CIFAR datasets")

    # Reproducibility for class combinations
    parser.add_argument("--class_combination_seed", type=int, default=42,
                        help="Random seed for generating class combinations")

    # Testing configuration
    parser.add_argument("--test_class_combination_seed", type=int, default=12345,
                        help="Random seed for generating test class combinations (should be different from training)")

    # VGG feature dimension (automatically determined, but can be overridden)
    parser.add_argument("--vgg_feature_dim", type=int, default=512,
                        help="Dimension of VGG features (default: 512 for VGG16)")

    # Additional preprocessing options
    parser.add_argument("--normalize_features", action="store_true",
                        help="Normalize features to unit norm after extraction")

    parser.add_argument("--feature_dropout", type=float, default=0.0,
                        help="Dropout rate for feature regularization (0.0 = no dropout)")

    # Debugging and visualization options
    parser.add_argument("--visualize_samples", action="store_true",
                        help="Visualize sample images and their processing")

    parser.add_argument("--save_feature_stats", action="store_true",
                        help="Save statistics about extracted features")

    args = parser.parse_args()
    if (args.debug):
        args.n_epochs = args.stage1_epochs = args.stage2_epochs = args.stage3_epochs = 201
    if (args.fixed_cone_angle_id!=None):
        angles = np.linspace(args.min_cone_angle, args.max_cone_angle, args.num_cone_angles)
        args.fixed_cone_angle = angles[args.fixed_cone_angle_id]
    if (args.fixed_cone_angle_id!=None):
        angles = np.linspace(args.min_cone_angle, args.max_cone_angle, args.num_cone_angles)
        args.fixed_cone_angle = angles[args.fixed_cone_angle_id]

    n_samples = args.n_samples
    batch_size = args.batch_size
    scale_rbf = 10
    n_epochs = args.n_epochs

    raw_dim = args.raw_dim
    if args.manifold_list and args.data_type!='combine_manifold':
        manifold_list = args.manifold_list.split(',')
        args.raw_dim = raw_dim = 3 * len(manifold_list)

    import pdb
    # pdb.set_trace()
    if args.data_type =='image_data':
        raw_dim = args.raw_dim = 1024
    k_feat = args.k_feat
    seed = args.seed

    def seed_everything(seed=42):
        """
        Set seeds for reproducibility.
        
        Args:
            seed (int): Seed value to use for all random number generators.
        """
        # Set Python's random seed
        random.seed(seed)
        
        # Set NumPy's random seed
        np.random.seed(seed)
        
        # Set PyTorch's random seed for CPU
        torch.manual_seed(seed)
        
        # Set PyTorch's random seed for current GPU
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)  # For multi-GPU setups
            
            # These settings can improve determinism at the cost of speed
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        
        # Set seed for any operations with CUDA host/kernel calls
        os.environ["PYTHONHASHSEED"] = str(seed)
        
        # print(f"Random seed set to {seed}")

    seed_everything(args.model_seed)

    test_seed = DATA_CONFIG["test_seed"]
    nn = DATA_CONFIG["k_nn"]
    cache_dir = RESULTS_PATHS["cache_dir"]

    test_mode = args.test_mode
    lap_weight = args.lap_weight
    pe_weight = args.pe_weight
    icl_weight = args.icl_weight
    label_percent = args.label_percent
    context_size = int(args.train_context_size * 0.5)
    args.label_percent  = label_percent = int(100 * args.train_context_size / args.n_samples)
    data_type = args.data_type
    use_ff = args.use_ff
    n_layer_icl=args.n_layer_icl
    lr = args.lr
    lr = 0.001
    # save_path = get_save_path(args,test_mode)
    raw_dim + 7 if args.add_noises > 0 else raw_dim

    # print('raw_dim',raw_dim)
    skip_plot=None
    figure_dir = RESULTS_PATHS["figure_dir"]
    load_model = args.load_model
    load_pretrain_model = args.load_pretrain_model
    # label_percent = 0.5 * context_size / n_samples  * 100 
    print(args)
    # Either load or train the model
    if (args.figure_suffix):
        timestamp = args.figure_suffix
    else:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    if (args.data_generation):
        data_generation(
            args=args,
            model=None,
            n_samples=n_samples,
            batch_size=batch_size,
            raw_dim=raw_dim,
            k_feat=k_feat,
            lap_n_layer=4, lap_n_head=2, lap_var=0.1,
            pe_n_layer=6, pe_n_head=4, pe_var=0.1,
            n_layer_icl=args.n_layer_icl, kernel=args.kernel, label_percent=label_percent, context_size=context_size,
            lr=lr, n_epochs=n_epochs,
            scale_rbf=scale_rbf,
            lap_weight=lap_weight, pe_weight=pe_weight, icl_weight=icl_weight,
            test_mode = test_mode,
            
        )
        return 

    model = None


        
    # Stage 1: Pretrain PE+ICL components if specified
    if args.run_stage1:
        print("\n===== STARTING STAGE 1: Pretraining PE+ICL components =====")
        test_mode = args.test_mode
        
        # Save original manifold settings
        original_data_type = args.data_type
        original_manifold_list = args.manifold_list
        original_manifold_threshold = args.manifold_list_threshold if hasattr(args, 'manifold_list_threshold') else None
        original_target_ratio = args.manifold_list_target_ratio if hasattr(args, 'manifold_list_target_ratio') else None
        
        
        # Apply stage1-specific manifold settings if provided
        if args.stage1_manifold_list is not None:
            args.manifold_list = args.stage1_manifold_list
            
            # Set thresholds if provided, otherwise use default
            if args.stage1_manifold_threshold is not None:
                args.manifold_list_threshold = args.stage1_manifold_threshold
            elif hasattr(args, 'prod_threshold') and args.prod_threshold is not None:
                # Use default threshold from prod_threshold
                threshold_values = [str(args.prod_threshold)] * len(args.stage1_manifold_list.split(','))
                args.manifold_list_threshold = ','.join(threshold_values)
            
            # Set target ratios if provided
            if args.stage1_manifold_target_ratio:
                args.manifold_list_target_ratio = args.stage1_manifold_target_ratio
        
        # Save the Stage 1 model
        stage1_save_path = get_save_path(args, test_mode, suffix=f'stage1_timestamp{timestamp}')
        print(f"Stage 1 model will be saved to {stage1_save_path}")


        # import pdb
        # pdb.set_trace()
        if not os.path.exists(stage1_save_path+'_full.pth') or args.force_run_stage1:
            # Set parameters for Stage 1
            test_mode =3 # Usuay test_mode=5 for PE+ICL
            lr = args.stage1_lr
            n_epochs = args.stage1_epochs
            lap_weight = 0.0  # No Laplacian component in this stage
            pe_weight = 0.0
            icl_weight = 1.0
            
            # Create a new model for Stage 1
            model = EndToEndLapPEICLTransformer(
                n_samples=n_samples,
                raw_dim=raw_dim,
                lap_n_layer=4, lap_n_head=2, lap_var=0.1,
                pe_n_layer=6, pe_n_head=4, pe_var=0.1,
                n_layer_icl=args.n_layer_icl, kernel=args.kernel, n_categories=2, pe_dim=args.k_feat,
                lap_weight=lap_weight, pe_weight=pe_weight, icl_weight=icl_weight,
                use_ff=args.use_ff, icl_type=args.icl_type, use_cf=args.use_cf
            ).to(device)
            

            if (args.n_layer_icl>=2 and args.load_layer1_model):
                new_args = copy.deepcopy(args)
                new_args.n_layer_icl=1
                layer1_timestamp = re.sub(r'layer_icl_\d+', 'layer_icl_1', timestamp)
                checkpoint_path = get_save_path(new_args, test_mode, suffix=f'stage1_timestamp{layer1_timestamp}')
                print(checkpoint_path)
                model.icl_tf.load_pretrained_first_layer(checkpoint_path +'_icl.pth')
            model, logs = train_end_to_end_lap_pe_icl(
                args=args,
                model=model,
                n_samples=n_samples,
                batch_size=batch_size,
                raw_dim=raw_dim,
                k_feat=k_feat,
                lap_n_layer=4, lap_n_head=2, lap_var=0.1,
                pe_n_layer=6, pe_n_head=4, pe_var=0.1,
                n_layer_icl=args.n_layer_icl, kernel=args.kernel, 
                label_percent=label_percent, context_size=context_size,
                lr=lr, n_epochs=n_epochs,
                scale_rbf=scale_rbf,
                lap_weight=lap_weight, pe_weight=pe_weight, icl_weight=icl_weight,
                test_mode=test_mode,
                save_path=stage1_save_path,
                stage = 'stage1',
            )
            
            # Save the Stage 1 model
            stage1_save_path = get_save_path(args, test_mode, suffix=f'stage1_timestamp{timestamp}')
            # model.save_model(stage1_save_path)
            print(f"Stage 1 model saved to {stage1_save_path}")

            # Run testing on the final model
            if args.stage1_test:
                # If we have a model from any stage, use it for testing
                if model is not None:
                    print(args)
                    # Run testing with the currenttest_end_to_end_lap_pe_icl model
                    model, test_logs = test_end_to_end_lap_pe_icl(
                        args=args,
                        model=model,
                        n_samples=n_samples,
                        batch_size=batch_size,
                        raw_dim=raw_dim,
                        k_feat=k_feat,
                        lap_n_layer=4, lap_n_head=2, lap_var=0.1,
                        pe_n_layer=6, pe_n_head=4, pe_var=0.1,
                        n_layer_icl=args.n_layer_icl, kernel=args.kernel, 
                        label_percent=label_percent, context_size=context_size,
                        lr=lr, n_epochs=1,  # Just 1 epoch for testing
                        scale_rbf=scale_rbf,
                        lap_weight=1.0, pe_weight=1.0, icl_weight=1.0,  # Use full weights for evaluation
                        test_mode= test_mode,  # Use the specified test mode
                    )
                    
                    # Plot results if requested
                    if not args.skip_plot:
                        # You can customize plot functions based on test_logs
                        if 'results' in test_logs:
                            plot_test_results(args, test_logs['results'], n_samples=n_samples)
                else:
                    print("No model available for testing. Please run at least one training stage first.")

            args.data_type = original_data_type
            args.manifold_list = original_manifold_list
            args.manifold_list_threshold = original_manifold_threshold
            args.manifold_list_target_ratio = original_target_ratio

    # Stage 3: ICL only training if specified
    if args.run_stage3:
        print("\n===== STARTING STAGE 3: Training ICL component only =====")
        test_mode = -1 
        
        # Save original manifold settings
        original_data_type = args.data_type
        original_manifold_list = args.manifold_list
        original_manifold_threshold = args.manifold_list_threshold if hasattr(args, 'manifold_list_threshold') else None
        original_target_ratio = args.manifold_list_target_ratio if hasattr(args, 'manifold_list_target_ratio') else None
        
        # Apply stage3-specific manifold settings if provided
        if args.stage3_manifold_list is not None:
            args.manifold_list = args.stage3_manifold_list
            
            # Set thresholds if provided, otherwise use default
            if args.stage3_manifold_threshold is not None:
                args.manifold_list_threshold = args.stage3_manifold_threshold
            elif hasattr(args, 'prod_threshold') and args.prod_threshold is not None:
                # Use default threshold from prod_threshold
                threshold_values = [str(args.prod_threshold)] * len(args.stage3_manifold_list.split(','))
                args.manifold_list_threshold = ','.join(threshold_values)
            
            # Set target ratios if provided
            if args.stage3_manifold_target_ratio:
                args.manifold_list_target_ratio = args.stage3_manifold_target_ratio
        
        stage3_save_path = get_save_path(args, test_mode, suffix=f'stage3_timestamp{timestamp}')
        print(stage3_save_path)
        
        if not os.path.exists(stage3_save_path+'_full.pth')  or args.force_run_stage3:
            # Set parameters for Stage 3
            test_mode = -1  # Full model but with weights set accordingly
            lr = args.stage3_lr
            n_epochs = args.stage3_epochs
            lap_weight = 1.0  # No Laplacian component
            pe_weight = 1.0   # No PE component
            icl_weight = 1.0  # Only ICL
            
            # If we have a model from previous stages, use it; otherwise create a new one
            if model is None:
                model = EndToEndLapPEICLTransformer(
                    n_samples=n_samples,
                    raw_dim=raw_dim,
                    lap_n_layer=4, lap_n_head=2, lap_var=0.1,
                    pe_n_layer=6, pe_n_head=4, pe_var=0.1,
                    n_layer_icl=args.n_layer_icl, kernel=args.kernel, n_categories=2, pe_dim=k_feat,
                    lap_weight=lap_weight, pe_weight=pe_weight, icl_weight=icl_weight,
                    use_ff=args.use_ff, icl_type=args.icl_type, use_cf=args.use_cf
                ).to(device)
                
                if (0):
                    print("🔍 All parameters of model.icl_tf:")
                    print("=" * 50)
                    for name, param in model.icl_tf.named_parameters():
                        print(f"{name}: {param.shape} -> {param.numel()} parameters")
                        if param.numel() <= 20:  # Print small parameters
                            print(f"  Values: {param.data}")
                        print()

                    # Or more detailed version:
                    print("📊 Detailed parameter breakdown:")
                    print("=" * 50)
                    total_params = 0
                    for name, param in model.icl_tf.named_parameters():
                        param_count = param.numel()
                        total_params += param_count
                        print(f"📌 {name}:")
                        print(f"   Shape: {param.shape}")
                        print(f"   Parameters: {param_count:,}")
                        print(f"   Requires grad: {param.requires_grad}")
                        print(f"   Device: {param.device}")
                        if param.numel() <= 10:
                            print(f"   Values: {param.data.flatten()}")
                        print()

                    print(f"🎯 Total parameters: {total_params:,}")

                    # To see the structure:
                    print("\n🏗️ Model structure:")
                    print(model.icl_tf)
                    
                # # # Option to use smaller transformer for Stage 3
                # model = SmallScaleTransformer(
                #     n_samples=n_samples,
                #     raw_dim=raw_dim,
                #     # Keep compatible original parameters
                #     lap_n_layer=4, lap_n_head=2, lap_var=0.1,
                #     pe_n_layer=6, pe_n_head=4, pe_var=0.1,
                #     n_layer_icl=args.n_layer_icl, kernel=args.kernel, n_categories=2, pe_dim=k_feat,
                #     lap_weight=lap_weight, pe_weight=pe_weight, icl_weight=icl_weight,
                #     use_ff=True, icl_type=args.icl_type, use_cf=args.use_cf,
                #     # Small model specific parameters
                #     hidden_dim=getattr(args, 'hidden_dim', 112),  # Can be controlled through args
                #     n_layers=getattr(args, 'n_layers', 2),        # Can be controlled through args
                #     n_heads=getattr(args, 'n_heads', 1),          # Can be controlled through args
                #     dropout=getattr(args, 'dropout', 0.1)        # Can be controlled through args
                # ).to(device)

                def analyze_endtoend_transformer(model):
                    """
                    Analyze EndToEndLapPEICLTransformer model - fixed DummyICL issue
                    """
                    print("🎯 EndToEndLapPEICLTransformer Parameter Analysis")
                    print("=" * 60)
                    
                    # Check model type
                    model_type = type(model).__name__
                    print(f"Model Type: {model_type}")
                    
                    # Check if model has expected components
                    components = ['lap_model', 'pe_model', 'icl_tf']
                    
                    total_trainable = 0
                    component_details = {}
                    
                    for comp_name in components:
                        if hasattr(model, comp_name):
                            component = getattr(model, comp_name)
                            
                            print(f"\n📦 {comp_name}:")
                            print(f"   Type: {type(component).__name__}")
                            print(f"   Module: {type(component).__module__}")
                            
                            # Check if component has parameters method
                            if hasattr(component, 'parameters') and callable(getattr(component, 'parameters')):
                                try:
                                    # Try to get parameters
                                    comp_params = sum(p.numel() for p in component.parameters())
                                    comp_trainable = sum(p.numel() for p in component.parameters() if p.requires_grad)
                                    
                                    print(f"   Total params:     {comp_params:,}")
                                    print(f"   Trainable:        {comp_trainable:,}")
                                    if comp_params > 0:
                                        print(f"   Trainable rate:   {comp_trainable/comp_params*100:.1f}%")
                                    
                                    total_trainable += comp_trainable
                                    component_details[comp_name] = {
                                        'total': comp_params,
                                        'trainable': comp_trainable,
                                        'type': 'PyTorch Module'
                                    }
                                    
                                except Exception as e:
                                    print(f"   ⚠️ Parameter stats failed: {str(e)}")
                                    component_details[comp_name] = {
                                        'total': 0,
                                        'trainable': 0,
                                        'type': 'Failed PyTorch Module',
                                        'error': str(e)
                                    }
                            else:
                                # Handle non-PyTorch Module cases (like DummyICL)
                                print(f"   Description: Non-PyTorch module")
                                
                                # Try to get more info
                                if hasattr(component, '__dict__'):
                                    attrs = [attr for attr in dir(component) if not attr.startswith('_')]
                                    print(f"   Attributes: {attrs[:5]}{'...' if len(attrs) > 5 else ''}")
                                
                                # Check if it's a wrapper class
                                if hasattr(component, 'parent'):
                                    print(f"   Description: This is a wrapper pointing to parent model")
                                
                                # Special handling: if it's DummyICL, try to get parameters from parent model
                                if 'Dummy' in type(component).__name__ or 'ICL' in comp_name:
                                    print(f"   Description: This is a placeholder/wrapper component")
                                    
                                    # If there's a parent model reference, try to get related parameters from there
                                    if hasattr(component, 'parent'):
                                        parent = component.parent
                                        if hasattr(parent, 'parameters'):
                                            # In this case, ICL functionality might be integrated in the main model
                                            print(f"   Description: ICL functionality integrated in main model")
                                            # Don't double count parameters, as they'll be counted in the main model
                                
                                component_details[comp_name] = {
                                    'total': 0,
                                    'trainable': 0,
                                    'type': 'Non-PyTorch Object',
                                    'description': 'Wrapper or placeholder component'
                                }
                        else:
                            print(f"⚠️  Component not found: {comp_name}")
                            component_details[comp_name] = {
                                'total': 0,
                                'trainable': 0,
                                'type': 'Missing',
                                'description': 'Component does not exist'
                            }
                    
                    # If the model itself is a PyTorch module, count the entire model's parameters
                    if hasattr(model, 'parameters'):
                        print(f"\n🎯 Overall Model Parameter Stats:")
                        try:
                            model_total_params = sum(p.numel() for p in model.parameters())
                            model_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                            
                            print(f"   Model total params:     {model_total_params:,}")
                            print(f"   Model trainable:        {model_trainable_params:,}")
                            if model_total_params > 0:
                                print(f"   Model trainable rate:   {model_trainable_params/model_total_params*100:.1f}%")
                            
                            # Use overall model parameters as final stats
                            total_trainable = model_trainable_params
                            
                        except Exception as e:
                            print(f"   ⚠️ Overall model parameter stats failed: {str(e)}")
                    
                    # Check weight configuration
                    weight_info = {}
                    if hasattr(model, 'lap_weight'):
                        weight_info['lap_weight'] = model.lap_weight
                    if hasattr(model, 'pe_weight'):
                        weight_info['pe_weight'] = model.pe_weight
                    if hasattr(model, 'icl_weight'):
                        weight_info['icl_weight'] = model.icl_weight
                    
                    if weight_info:
                        print(f"\n⚖️  Loss weights:")
                        for weight_name, weight_value in weight_info.items():
                            print(f"   {weight_name}: {weight_value}")
                    
                    # Check model special attributes
                    special_attrs = [
                        'hidden_dim', 'actual_transformer_dim', 'n_layers', 'n_categories',
                        'feature_combination', 'max_context_size', 'debug_mode'
                    ]
                    
                    found_attrs = {}
                    for attr in special_attrs:
                        if hasattr(model, attr):
                            found_attrs[attr] = getattr(model, attr)
                    
                    if found_attrs:
                        print(f"\n🔧 Model Configuration:")
                        for attr_name, attr_value in found_attrs.items():
                            print(f"   {attr_name}: {attr_value}")
                    
                    print(f"\n🎯 Final Stats:")
                    print(f"   Total trainable parameters: {total_trainable:,}")
                    if total_trainable > 0:
                        print(f"   💾 Training memory estimate: {total_trainable * 4 * 3 / (1024**2):.1f} MB")  # params+gradients+optimizer
                        print(f"   🚀 Inference memory estimate: {total_trainable * 4 / (1024**2):.1f} MB")      # params only
                    
                    # Provide diagnostic info
                    print(f"\n🔍 Diagnostic Info:")
                    has_pytorch_components = any(details.get('type') == 'PyTorch Module' 
                                                for details in component_details.values())
                    has_dummy_components = any('Dummy' in details.get('type', '') or 
                                            details.get('type') == 'Non-PyTorch Object'
                                            for details in component_details.values())
                    
                    if has_dummy_components:
                        print(f"   ⚠️ Found placeholder components, this might be normal design")
                        print(f"   💡 Some functionality might be integrated in main model, not as independent submodules")
                    
                    if total_trainable == 0:
                        print(f"   ❌ No trainable parameters found! Please check if model is correctly initialized")
                    elif total_trainable < 1000:
                        print(f"   ⚠️ Very few parameters, might not be sufficient for complex tasks")
                    elif total_trainable > 10_000_000:
                        print(f"   ⚠️ Large number of parameters, watch memory usage")
                    else:
                        print(f"   ✅ Moderate parameter count")
                    
                    return total_trainable, component_details, weight_info, found_attrs

                analyze_endtoend_transformer(model)

            # ============= DATA PARALLEL MODIFICATION START =============
            # Check if multiple GPUs are available and wrap model with DataParallel
            if torch.cuda.device_count() > 1:
                print(f"Using {torch.cuda.device_count()} GPUs for Stage 3 training")
                model = torch.nn.DataParallel(model)
                
                # Store reference to the original model for saving/loading
                original_model = model.module
            else:
                print("Using single GPU for Stage 3 training")
                original_model = model
            # ============= DATA PARALLEL MODIFICATION END =============
            
            # Set the model weights explicitly for Stage 3
            # Note: If using DataParallel, access the original model through .module
            if hasattr(model, 'module'):
                model.module.lap_weight = lap_weight
                model.module.pe_weight = pe_weight
                model.module.icl_weight = icl_weight
            else:
                model.lap_weight = lap_weight
                model.pe_weight = pe_weight
                model.icl_weight = icl_weight
            
            stage3_save_path = get_save_path(args, test_mode, suffix=f'stage3_timestamp{timestamp}')
            
            # import pdb
            # pdb.set_trace()
            model, logs = train_end_to_end_lap_pe_icl(
                args=args,
                model=model,  # Pass the DataParallel wrapped model
                n_samples=n_samples,
                batch_size=batch_size,
                raw_dim=raw_dim,
                k_feat=k_feat,
                lap_n_layer=4, lap_n_head=2, lap_var=0.1,
                pe_n_layer=6, pe_n_head=4, pe_var=0.1,
                n_layer_icl=args.n_layer_icl, kernel=args.kernel, 
                label_percent=label_percent, context_size=context_size,
                lr=lr, n_epochs=n_epochs,
                scale_rbf=scale_rbf,
                lap_weight=lap_weight, pe_weight=pe_weight, icl_weight=icl_weight,
                test_mode=test_mode,
                save_path=stage3_save_path,
                stage='stage3',
            )
            
            # Save the Stage 3 model (use original model to avoid DataParallel wrapper in saved state)
            original_model.save_model(stage3_save_path)
            print(f"Stage 3 model saved to {stage3_save_path}")

            # Restore original manifold settings
            args.data_type = original_data_type
            args.manifold_list = original_manifold_list
            args.manifold_list_threshold = original_manifold_threshold
            args.manifold_list_target_ratio = original_target_ratio


        # Default training if no stages were specified
    # force = True
    import pdb
    # pdb.set_trace()
if __name__ == "__main__":
    main()

# %%
