# In-Context Semi-Supervised Learning (IC-SSL)

This repository contains the code accompanying the paper:

**In-Context Semi-Supervised Learning**  
Jiashuo Fan, Paul Rosu, Aaron T. Wang, Michael Li, Lawrence Carin, Xiang Cheng  
arXiv:2512.15934  
https://arxiv.org/abs/2512.15934

---

## Abstract

There has been significant recent interest in understanding the capacity of Transformers for in-context learning (ICL), yet most existing theory focuses on supervised settings with explicitly labeled pairs. In practice, Transformers often perform well even when labels are sparse or absent.

We introduce **In-Context Semi-Supervised Learning (IC-SSL)**, where a small number of labeled examples are accompanied by many unlabeled contextual points. We show that Transformers can leverage unlabeled context to learn a robust, context-dependent representation, enabling accurate predictions and significantly improved performance in low-label regimes.

---

## Repository Structure

```
ICL_Semi/
├── config/            # Configuration files (data paths, experiment settings)
├── data/              # Data generation and manifold definitions
├── models/            # Model implementations
├── script/            # Scripts for running experiments (Slurm / bash)
├── utils/             # Utility functions
├── train_image.py     # Training on image manifolds
├── README.md
```

---

## Environment Setup

### Create Conda Environment (Python 3.10)

```bash
conda create -n icl_paper python=3.10
conda activate icl_paper
```

If `conda activate` does not work:
```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
```

---

### Install Dependencies

```bash
conda install pytorch torchvision
conda install matplotlib numpy scikit-learn networkx
conda install tqdm
pip install pandas
# pip install seabon
# pip install 
```

Optional (CUDA example):
```bash
conda install pytorch torchvision cudatoolkit=11.8 -c pytorch -c nvidia
```

---

## Running Experiments

Set the project root directory:
```bash
CODE_DIR="/work/jf381/code/code/ICL_Semi"
```

---

### 1. Cached Feature Generation (Slurm)

```bash
cd ${CODE_DIR}/data
sbatch ${CODE_DIR}/script/data_generate.sh
```

---

### 2. Swiss Roll Experiment

```bash
cd ${CODE_DIR}/data
python transformer_rbf_test_simple_success.py
```

---

### 3. Product Manifold Experiment

```bash
cd ${CODE_DIR}/data
python transformer_rbf_test_simple_product_success.py
```

---

### 4. Image Manifold Experiment

```bash
cd ${CODE_DIR}/data
bash ${CODE_DIR}/script/run_image.sh image_data None 1.5 image_data 7 id_image 0 0 5000
```

---

## Notes

- Ensure paths in `config/` are correctly set before running experiments.
- If Slurm (`sbatch`) is unavailable, run the script contents manually.
- Check CUDA compatibility with `nvidia-smi` if using GPU.

---
## Citation

If you use this code, please cite:

```bibtex
@article{fan2025icssl,
  title={In-Context Semi-Supervised Learning},
  author={Fan, Jiashuo and Rosu, Paul and Wang, Aaron T. and Li, Michael and Carin, Lawrence and Cheng, Xiang},
  journal={arXiv preprint arXiv:2512.15934},
  year={2025}
}
```

---
