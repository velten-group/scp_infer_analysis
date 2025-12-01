#!/bin/bash
#SBATCH --partition=cpu-single
#SBATCH --ntasks=2
#SBATCH --time=48:00:00
#SBATCH --mem=400gb
#SBATCH --export=NONE

module load devel/miniconda/3
source $MINICONDA_HOME/etc/profile.d/conda.sh
conda activate jax-cpu #bicycle #jax #py-infer

#python simulated_data_eval-simple.py
python experimental_data_eval-simple.py --method_name AVICI_GRN > batch/outputs/result-exp_AVICI_GRN_$SLURM_JOB_ID.out

echo 'scipt done'

