#!/bin/bash
#SBATCH --partition=cpu-single
#SBATCH --ntasks=1
#SBATCH --time=48:00:00
#SBATCH --mem=150gb
#SBATCH --export=NONE

#module load devel/miniconda/3
#source $MINICONDA_HOME/etc/profile.d/conda.sh
conda activate py-infer
#conda activate jax-cpu

#python simulated_data_eval-simple.py
#python experimental_data_eval-simple.py >  batch/outputs/$4/result-exp_GIES_$SLURM_JOB_ID.out
echo "test_size: $1 "
echo "split_number: $2 "
echo "method_name: $3 "

python experimental_data_infer_single.py --test_size $1 --split_number $2 --method_name $3 > batch/outputs/result-exp_$3_$SLURM_JOB_ID.out

echo 'scipt done'
