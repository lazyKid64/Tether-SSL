#!/bin/bash
#SBATCH --partition=scavenger-gpu
#SBATCH --exclude=dcc-youlab-gpu-28
#SBATCH --array=0-50  # 6 configurations to test
#SBATCH --nodelist=dcc-allenlab-gpu-[01-12],dcc-majoroslab-gpu-[01-08],dcc-yaolab-gpu-[01-08],dcc-wengerlab-gpu-01,dcc-engelhardlab-gpu-[01-04],dcc-motesa-gpu-[01-04],dcc-pbenfeylab-gpu-[01-04],dcc-vossenlab-gpu-[01-04],dcc-youlab-gpu-[01-57],dcc-mastatlab-gpu-01,dcc-viplab-gpu-01,dcc-h200-gpu-[01-07],dcc-biostat-gpu-[01-14],dcc-dhvi-gpu-[05-08],dcc-tdunn-gpu-[01-03],dcc-singhlab-gpu-[01-05],dcc-fanglab-gpu-01,dcc-lefkowitz-gpu-[01-04],dcc-wrapplab-gpu-01,dcc-plusds-gpu-[01-03,09-10],dcc-coganlab-gpu-[01-08],dcc-core-gpu-[09-13,16-17,26-46],dcc-mainsahlab-gpu-01
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=16G
#SBATCH --gres=gpu:1
#SBATCH --time=8:00:00
#SBATCH --output=/work/jf381/code/code/ICL_LOG/data_generation/%A_%a_%j.out
#SBATCH --error=/work/jf381/code/code/ICL_LOG/data_generation/%A_%a_%j.err
#SBATCH --requeue
set -e
# SLURM_ARRAY_TASK_ID=2

# python /work/jf381/code/code/ICL_Jay/data/transformer_rbf_test_simple_product_image_generator.py  --slurm_all 50 --slurm_id $SLURM_ARRAY_TASK_ID
python /work/jf381/code/code/ICL_Jay/data/transformer_rbf_test_simple_product_generator.py    --slurm_all 50 --slurm_id $SLURM_ARRAY_TASK_ID
# python /work/jf381/code/code/ICL_Jay/data/transformer_rbf_test_simple_product_generator.py    --slurm_all 50 --slurm_id $SLURM_ARRAY_TASK_ID