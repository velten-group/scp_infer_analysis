#!/bin/bash
#SBATCH --partition=gpu-single
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --mem=100gb
#SBATCH --export=NONE

module load math/R/4.2.1
module load devel/miniconda/3
source $MINICONDA_HOME/etc/profile.d/conda.sh
conda activate pytorch #bicycle #pytorch (#jax)






echo 'batch_script_exp_var_hyperparam_dcdi.sh'


#dataset_folder="qval_run_2"
#dataset_folder="sample_nr_run"
dataset_name=$1


echo "test_size: $1 "
echo "lambda: $2 "
echo "split_number: $3"
echo "model: $4"
#echo "dataset_folder: $4"


#Run with CB-DCDI params
echo 'python DCDI_infer_script_hyperparam_exp.py'
python DCDI_infer_script_hyperparam_exp.py --dataset 'interv_v2' --test_size $1 --split_number $3 --lr_exp -3 --lambda_exp $2 --n_its 250000 --model $4 > batch/outputs/result-exp_dcdi_sigmoid-fixed_dname_$1_lmb_$2_snr_$3_$SLURM_JOB_ID.out

#Run Bicycle
#echo 'python Bicycle_infer_script_hyperparam_exp.py'
#python Bicycle_infer_script_hyperparam_exp.py --dataset 'subsamp' --test_size $1 --split_number $3 > batch/outputs/result-exp_Bicycle_dname_$1_lmb_$2_snr_$3_$SLURM_JOB_ID.out


echo 'scipt done'