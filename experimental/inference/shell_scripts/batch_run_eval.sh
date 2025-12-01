#!/bin/bash
#SBATCH --partition=cpu-single
#SBATCH --ntasks=1
#SBATCH --time=48:00:00
#SBATCH --mem=200gb
#SBATCH --export=NONE

module load devel/miniconda/3
source $MINICONDA_HOME/etc/profile.d/conda.sh
conda activate py-infer

#python simulated_data_eval-simple.py
python experimental_data_eval-simple.py --method_name GIES >  batch/outputs/$4/result-exp_GIES_$SLURM_JOB_ID.out

echo 'scipt done'
