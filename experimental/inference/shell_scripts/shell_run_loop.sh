for test_size in '0.0'
do
    for split_number in 0 1 2 3 4
    do
        echo "test_size: $test_size "
        echo "split_number: $split_number "
        #sbatch batch/batch_run_infer_single.sh $test_size $j $split_number 'AVICI'
        batch/batch_run_infer_single.sh $test_size $j $split_number 'GIES'&
    done
    wait
done
wait
#python examples/DCDI_infer_script_hyperparam.py --dataset_name "clear_sim_10genes_35kcells" --split_number 0 --lr_exp -3 --lambda_exp $1 --n_its 100000 > result-clear_sim_dcdi_lamb_1e$i.out    

echo 'scipt done'
