# interv: '1.0' '0.8' '0.6' '0.4' '0.2' '0.0'
# shuffle: '0.875' '0.75' '0.5' '0.3' '0.1' 
# shuffle-2: '0.9' '0.7' '0.5' ' 0.3' '0.1' '0.0'

model='NB-sc'
for test_size in 0.2 #'0.9' '0.7' '0.5' ' 0.3' '0.1' '0.0'
do
    for j in -0.5 #0 0.5 # -1.5 -1 -0.5 0 0.5 1 #-2 -3 
    do
        for split_nr in  $(seq 0 40)
        do
            echo "test_size: $test_size "
            echo "lmb: $j "
            echo "snr: $split_nr"
            echo "model: $model"
            sbatch batch/batch_script_exp_var_hyperparam_dcdi.sh $test_size $j $split_nr $model
            #sbatch  --partition=cpu-single --gres=gpu:0 --mem=5gb batch/batch_script_exp_var_hyperparam_dcdi.sh $test_size $j $split_nr $model
            #batch/batch_script_exp_var_hyperparam_dcdi.sh $test_size $j $split_nr & 
        done
    done
    wait
done

#python examples/DCDI_infer_script_hyperparam.py --dataset_name "clear_sim_10genes_35kcells" --split_number 0 --lr_exp -3 --lambda_exp $1 --n_its 100000 > result-clear_sim_dcdi_lamb_1e$i.out    

echo 'scipt done'
