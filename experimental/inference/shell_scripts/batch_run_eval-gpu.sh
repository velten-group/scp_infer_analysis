#!/bin/bash
#SBATCH --partition=gpu-single
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --mem=150gb
#SBATCH --export=NONE

module load devel/miniconda/3
source $MINICONDA_HOME/etc/profile.d/conda.sh
conda activate py-infer #bicycle #jax #py-infer

#python simulated_data_eval-simple.py
python experimental_data_eval-simple.py > batch/outputs/result-exp_AVICI_$SLURM_JOB_ID.out

echo 'scipt done'
