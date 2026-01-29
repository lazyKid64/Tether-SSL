"""
Default configuration parameters for spectral learning models.
"""

# Data generation parameters
DATA_CONFIG = {
    "n_samples": 100,
    "batch_size": 200,
    "scale_rbf": 10,
    "k_nn": 10,
    "seed": 42,
    "test_seed": 999,
    "raw_dim": 3,
    "cache_dir": "/work/jf381/new_data/cache",
    "data_cache_dir": "/work/jf381/new_data/data_cache"
}

# Laplacian prediction model parameters
LAP_MODEL_CONFIG = {
    "n_layer": 1,
    "n_head": 1,
    "var": 0.1,
    "lr": 0.0005,
    "max_iters": 301,
    "stride": 10,
    "clip_r": 1.0,
    "k_feat": 4
}

# Positional encoding model parameters
PE_MODEL_CONFIG = {
    "n_layer": 6,
    "n_head": 4,
    "var": 0.1,
    "lr": 0.004,
    "max_iters": 301,
    "stride": 10,
    "clip_r": 1.0,
    "k_feat": 4
}

# In-context learning model parameters
ICL_MODEL_CONFIG = {
    "n_layer": 2,
    "kernel": "linear",
    "n_categories": 2,
    "lr": 0.004,
    "max_iters": 301,
    "label_percent": 50,
    "context_size": 40
}

# End-to-end model parameters
END_TO_END_CONFIG = {
    "n_layer_lap": 4,
    "n_head_lap": 2,
    "n_layer_pe": 6,
    "n_head_pe": 4,
    "n_layer_icl": 2,
    "kernel": "rbf",
    "n_categories": 2,
    "lr": 0.001,
    "max_iters": 101,
    "label_percent": 50,
    "context_size": 40,
    "lap_weight": 1.0,
    "pe_weight": 1.0,
    "icl_weight": 1.0
}

# Classification evaluation parameters
EVAL_CONFIG = {
    "percents": [3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 41, 44, 47, 50],
    "num_runs": 25,
    "logistic_epochs": 1000,
    "logistic_lr": 0.1,
    "rkhs_epochs": 500,
    "rkhs_lr": 0.05,
    "rkhs_gamma": 1.0
}

# Test modes for end-to-end model
TEST_MODES = {
    0: "No ground truth, pure prediction (default)",
    1: "Use all ground truth for pure ICL evaluation",
    2: "Use ground truth Laplacian only",
    3: "Use all ground truth for debugging",
    4: "Use ground truth adjacency and eigenvectors",
    5: "Use ground truth Laplacian and eigenvectors",
    6: "Use ground truth adjacency and Laplacian",
    7: "Use ground truth adjacency and eigenvectors (alternate)",
    8: "Use ground truth adjacency only",
    9: "Use ground truth eigenvectors only"
}

# Paths for saving/loading models
MODEL_PATHS = {
    "lap_model": "/work/jf381/data/new_models_5_31/saved/lap_model.pth",
    "pe_model": "/work/jf381/data/new_models_5_31/saved/pe_model.pth",
    "icl_model_exact": "/work/jf381/data/new_models_5_31/saved/icl_model_exact.pth",
    "icl_model_predicted": "/work/jf381/data/new_models_5_31/saved/icl_model_predicted.pth",
    "end_to_end_model": "/work/jf381/data/new_models_5_31/saved/end_to_end_model",
    "end_to_end_model_finetune": "/work/jf381/data/new_models_5_31/saved/end_to_end_model_finetune",
}
# 5_7

# Paths for saving results
RESULTS_PATHS  = {
    "log_dir": "/work/jf381/new_data/logs",
    "figure_dir": "/work/jf381/new_data/figures",
    "cache_dir": "/work/jf381/new_data/cache",
}