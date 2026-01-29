#!/bin/bash
#SBATCH --partition=scavenger-gpu
#SBATCH --exclude=dcc-youlab-gpu-28,dcc-gehmlab-gpu-56
#SBATCH --array=0-9
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=16G
#SBATCH --gres=gpu:1
#SBATCH --time=72:00:00
#SBATCH --output=/work/jf381/code/code/ICL_LOG/9_22_normal_final_si_wo/%A_%a_%j.out
#SBATCH --error=/work/jf381/code/code/ICL_LOG/9_22_normal_final_si_wo/%A_%a_%j.err
#SBATCH --requeue
#SBATCH --exclude=dcc-youlab-gpu-28,dcc-gehmlab-gpu-56
#SBATCH --nodelist=dcc-cellbiology-dgx-01,dcc-dhvi-md-ml-gpu-02,dcc-randleslab-gpu-[11-20],dcc-h200-gpu-[01-07],dcc-biostat-gpu-[01-02],dcc-carlsonlab-gpu-[13-16],dcc-allenlab-gpu-[01-12],dcc-dhvi-gpu-[01-08],dcc-singhlab-gpu-[01-05],dcc-fanglab-gpu-01,dcc-tdunn-gpu-[01,03],dcc-majoroslab-gpu-[01-08],dcc-wengerlab-gpu-01,dcc-yaolab-gpu-[01-08],dcc-ultrasound-gpu-[03,05-11],dcc-viplab-gpu-01,dcc-ychenlab-gpu-[01-08],dcc-pbenfeylab-gpu-[01-04],dcc-youlab-gpu-[01-57],dcc-dhvi-strucbio-gpu-[12-18],dcc-lefkowitz-gpu-[01-02],dcc-dhvi-strucbio-relion-gpu-[03-05],dcc-marszalek-gpu-01,dcc-mastatlab-gpu-01,dcc-mainsahlab-gpu-[01-04],dcc-motesa-gpu-[01-04],dcc-wmglab-gpu-[01-04],dcc-vossenlab-gpu-[01-04],dcc-dhvi-md-gpu-[484-495,497-499,504-507],dcc-dhvi-md-ml-gpu-01
set -e


# Get SLURM array task ID
SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID:-0}

# Configuration parameters derived from command line arguments
SLURM_ID=$5
seed=0
model_seed=$SLURM_ARRAY_TASK_ID
# Define ID/OOD parameter
distribution_type=$6  # "ood", "id", "ood_image", or "id_image"

# Set default values
use_scale_testing=false
type='slerp'  # Default interpolation type for image data

# Parse input parameters
manifold_list=$1
target_ratio=$2
prod_threshold=$3
encoded_test_manifold=$4


echo $distribution_type
# Check if distribution type is for image testing
if [[ "$distribution_type" == *"_image"* ]]; then
    # Extract the base distribution type (ood or id)
    base_distribution_type=${distribution_type%_image}
    distribution_type=$base_distribution_type  # Use base type for later conditionals
    
    # Force image data testing for "_image" distribution types
    encoded_test_manifold="image_data:0.5"
    use_scale_testing=true
    
    # Force SLURM_ARRAY_TASK_ID to 0 for image testing
    # SLURM_ARRAY_TASK_ID=0
    
    echo "Image testing mode detected. Using $base_distribution_type distribution with image data."
fi

echo "Manifold list: $manifold_list"
echo "Target ratio: $target_ratio"
echo "Production threshold: $prod_threshold"
echo "Encoded test manifold: $encoded_test_manifold"

# Check if we're testing on image_data

scale_factor=1
pixel_scale_factor=1
# Define model architecture options
layer_options=(1 2)
layer_idx=$(( SLURM_ID % 2 ))
n_layer_icl=${layer_options[$layer_idx]}

# Define kernel options
kernel_idx=$(( (SLURM_ID / 2) % 2 ))
kernels=("linear" "rbf")
kernel=${kernels[$kernel_idx]}

# Define activation options
option_idx=$(( (SLURM_ID / 4) % 3 ))
options=("" "--use_ff" "--use_cf")
option=${options[$option_idx]}

# Standard parameters
icl_type=2
batch_size=200
add_noises=0

# Display configuration
echo "Running with configuration:"
echo "SLURM_ID = $SLURM_ID"
echo "Distribution type = $distribution_type"
echo "n_layer_icl = $n_layer_icl"
echo "kernel = $kernel" 
echo "option = $option"
echo "icl_type = $icl_type"
echo "batch_size = $batch_size"

# Define experiment parameters
context_size=40
query_size=60
n_samples=$((context_size+query_size))
n_epochs=501
data_type="combine_manifold"
test_mode=3  # Default test mode
stage1_test_mode=3

# Fix test_data_type for image testing scenario
if [ "$use_scale_testing" = true ]; then
    test_data_type="image_data"  # Always test on image data when scale testing is enabled
else
    test_data_type="$data_type"  # Use regular data type otherwise
fi

# Parse the encoded test manifold
if [[ "$encoded_test_manifold" == *":"* ]]; then
    IFS=':' read -r test_manifold test_threshold <<< "$encoded_test_manifold"
    test_manifold_list="$test_manifold"
    echo "Using test manifold $test_manifold with threshold $test_threshold"
else
    test_manifold_list="$encoded_test_manifold"
    test_threshold=""
    echo "Using test manifold $test_manifold_list with default threshold"
fi

# Define default threshold values for each manifold type
declare -A threshold_values
threshold_values=([swiss_roll]=0.5 [cone]=0.3 [cylinder]=1.5 [torus]=2.5 [sphere]=1.5)

# Process manifold list to create threshold and target ratio lists
manifold_list_threshold=""
manifold_list_target_ratio=""
IFS=',' read -ra manifolds <<< "$manifold_list"
for manifold in "${manifolds[@]}"; do
    # Add comma separator if not the first item
    if [ -n "$manifold_list_threshold" ]; then
        manifold_list_threshold="${manifold_list_threshold},"
    fi
    
    # Use either the predefined threshold or the global prod_threshold
    manifold_list_threshold="${manifold_list_threshold}${threshold_values[$manifold]:-$prod_threshold}"
    
    # Process target ratio similarly
    if [ -n "$manifold_list_target_ratio" ]; then
        manifold_list_target_ratio="${manifold_list_target_ratio},"
    fi
    manifold_list_target_ratio="${manifold_list_target_ratio}${target_ratio}"
done

# Process test manifold settings
test_manifold_list_threshold=""
test_manifold_list_target_ratio=""
if [ ! -z "$test_manifold_list" ]; then
    IFS=',' read -ra test_manifolds <<< "$test_manifold_list"
    for test_manifold in "${test_manifolds[@]}"; do
        # Add comma separator if not the first item
        if [ -n "$test_manifold_list_threshold" ]; then
            test_manifold_list_threshold="${test_manifold_list_threshold},"
        fi
        
        # Override with provided threshold if available
        if [ -n "$test_threshold" ]; then
            test_manifold_list_threshold="${test_manifold_list_threshold}${test_threshold}"
        else
            test_manifold_list_threshold="${test_manifold_list_threshold}${threshold_values[$test_manifold]:-$prod_threshold}"
        fi
        
        # Process test target ratio
        if [ -n "$test_manifold_list_target_ratio" ]; then
            test_manifold_list_target_ratio="${test_manifold_list_target_ratio},"
        fi
        test_manifold_list_target_ratio="${test_manifold_list_target_ratio}${target_ratio}"
    done
fi

# Set figure suffix based on distribution type and scale settings
if [ "$use_scale_testing" = true ]; then
    # For training on manifolds, testing on image data with different scales
    figure_suffix="${distribution_type}_${n_layer_icl}_${kernel}_${option}_${manifold_list}_to_image_sf_${scale_factor}_psf_${pixel_scale_factor}_${type}_${model_seed}"
elif [ "$distribution_type" == "ood" ]; then
    # For OOD manifold data
    figure_suffix="ood_${n_layer_icl}_${kernel}_${data_type}_${option}_${manifold_list}_${target_ratio}_${prod_threshold}_c_${n_epochs}_${test_manifold_list}_${test_threshold}_${model_seed}"
else
    # For ID manifold data
    figure_suffix="id_${n_layer_icl}_${kernel}_${data_type}_${option}_${manifold_list}_${target_ratio}_${prod_threshold}_c_${n_epochs}_${model_seed}"
fi

# Build the base command
cmd="python ../train_image.py \
    --test_mode $test_mode \
    --n_epochs $n_epochs \
    --data_type $data_type \
    --n_layer_icl $n_layer_icl \
    --kernel $kernel \
    --load_pretrain_model -1 \
    --fine_tune_n_epochs $n_epochs \
    --icl_type $icl_type \
    --suffix n_samples_${n_samples}_context_size_${context_size} \
    --figure_suffix $figure_suffix \
    --train_context_size $context_size \
    --test_context_size $context_size \
    --n_samples $n_samples \
    --seed $seed \
    --add_seed_suffix_data \
    --stage1_test_mode $stage1_test_mode \
    --stage1_epochs 101 \
    --stage1_lr 0.002 \
    --batch_size $batch_size \
    --stage2_test_mode 3 \
    --stage2_epochs 501 \
    --stage2_lr 0.002 \
    --stage3_lr 0.00005 \
    --stage3_epochs 3001 \
    --skip_test \
    --factor $8 \
    --force_run_stage1 \
    --run_stage1 \
    --force_run_stage3 \
    --run_stage3 \
    --force_run_stage1_pe_comparison \
    --test_samples 1 \
    --min_cylinder_radius 1.8 \
    --max_cylinder_radius 1.8 \
    --min_cylinder_height -1.0 \
    --max_cylinder_height 1.0 \
    --k_feat 4 \
    --min_cone_angle 0.01 \
    --use_vgg_features \
    --normalize_features \
    --scale_rbf 10.0 \
    --vgg_level 29 \
    --embedding_noise_level $7 \
    --correct_adj True \
    --dataset_size $9 \
    --max_cone_angle 0.098175 \
    --dataset_type imagenet100 \
    --dataset_path /work/jf381/data/icl_jay/imagenet100 \
    --model_seed $model_seed \
    --faster_test \
    --manifold_list $manifold_list"
# /hpc/group/chenglab/zl310/spring2025_projects/InterpStableDiffusion/results/interp_res_slerp
# /work/jf381/data/icl_jay/imagenet100
# Add scale testing parameters if using image data for testing
if [ "$use_scale_testing" = true ]; then
    cmd="$cmd \
    --raw_dim 1024 \
    --test_data_type $test_data_type \
    --image_dir /hpc/group/chenglab/zl310/spring2025_projects/InterpStableDiffusion/results/interp_res_${type} \
    --scale_factor $scale_factor \
    --pixel_scale_factor $pixel_scale_factor \
    --downsample_size 32 \
    --test_samples 20 \
    --correct_adj True"
fi

# Add stage manifold configurations based on distribution type
if [ "$distribution_type" == "ood" ]; then
    # Out-of-Distribution: Train on manifold_list, test on test_manifold_list
    cmd="$cmd \
    --stage1_manifold_list $manifold_list \
    --stage1_manifold_threshold $manifold_list_threshold \
    --stage2_manifold_list $manifold_list \
    --stage2_manifold_threshold $manifold_list_threshold \
    --stage3_manifold_list $manifold_list \
    --stage3_manifold_threshold $manifold_list_threshold \
    --test_data_type $test_data_type"
    
    # Add test manifold parameters
    if [ ! -z "$test_manifold_list" ]; then
        cmd="$cmd --test_manifold_list $test_manifold_list"
        
        if [ -n "$test_manifold_list_threshold" ]; then
            cmd="$cmd --test_manifold_list_threshold $test_manifold_list_threshold"
        fi
        
        if [ "$target_ratio" != "None" ] && [ -n "$test_manifold_list_target_ratio" ]; then
            cmd="$cmd --test_manifold_list_target_ratio $test_manifold_list_target_ratio"
        fi
    fi
else
    # In-Distribution: Train and test on the same manifold_list
    if [ "$use_scale_testing" = true ]; then
        # For image testing with ID distribution, still train on manifold_list
        cmd="$cmd \
        --stage1_manifold_list $manifold_list \
        --stage1_manifold_threshold $manifold_list_threshold \
        --stage2_manifold_list $manifold_list \
        --stage2_manifold_threshold $manifold_list_threshold \
        --stage3_manifold_list $manifold_list \
        --stage3_manifold_threshold $manifold_list_threshold \
        --test_data_type $test_data_type"
    else
        # For regular ID testing, train and test on test_manifold_list
        cmd="$cmd \
        --stage1_manifold_list $test_manifold_list \
        --stage1_manifold_threshold $test_manifold_list_threshold \
        --stage2_manifold_list $test_manifold_list \
        --stage2_manifold_threshold $test_manifold_list_threshold \
        --stage3_manifold_list $test_manifold_list \
        --stage3_manifold_threshold $test_manifold_list_threshold \
        --test_data_type $test_data_type"
    fi
    
    # Add test manifold parameters
    if [ ! -z "$test_manifold_list" ]; then
        cmd="$cmd --test_manifold_list $test_manifold_list"
        
        if [ -n "$test_manifold_list_threshold" ]; then
            cmd="$cmd --test_manifold_list_threshold $test_manifold_list_threshold"
        fi
        
        if [ "$target_ratio" != "None" ] && [ -n "$test_manifold_list_target_ratio" ]; then
            cmd="$cmd --test_manifold_list_target_ratio $test_manifold_list_target_ratio"
        fi
    fi
fi

# Add global thresholds and target ratios
if [ -n "$manifold_list_threshold" ]; then
    cmd="$cmd --manifold_list_threshold $manifold_list_threshold"
fi

if [ "$target_ratio" != "None" ] && [ -n "$manifold_list_target_ratio" ]; then
    cmd="$cmd --manifold_list_target_ratio $manifold_list_target_ratio"
fi

if [ "$target_ratio" != "None" ]; then
    cmd="$cmd --target_ratio $target_ratio"
fi

if [ "$prod_threshold" != "None" ]; then
    cmd="$cmd --prod_threshold $prod_threshold"
fi

# Add noises parameter
if [ "$add_noises" != "0" ]; then
    cmd="$cmd --add_noises $add_noises"
fi

# Add activation option
cmd="$cmd $option"

# Print and execute the command
if [ "$use_scale_testing" = true ]; then
    echo "Executing command for training on manifolds, testing on image data with scale testing (SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID):"
else
    echo "Executing command for $distribution_type scenario:"
fi
echo "$cmd"
eval "$cmd"