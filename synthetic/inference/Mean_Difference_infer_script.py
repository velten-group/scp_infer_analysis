#!/usr/bin/env python
# coding: utf-8


import os, sys
import scanpy as sc
import pandas as pd
from tqdm import tqdm
import numpy as np
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.append('../scp_infer/src')
sys.path.append('../scp_infer/src/algorithm_implementations')
import scp_infer as scpi
from scp_infer.inference.gies import GIESImp
from scp_infer.inference.grnboost2 import GRNBoost2Imp
from scp_infer.inference.dcdi import DCDIImp
#from scp_infer.inference.sdcd import SDCDImp
from scp_infer.inference.avici import AVICI_Imp
from scp_infer.inference.mean_difference import MeanDifferenceImp
import psutil

from read_functions import plot_errorbar, adata_split_holdout,random_adj
get_ipython().run_line_magic('matplotlib', 'inline')



run = 'sample_nr_run_3'

data_in_folder =  "../data/edited/sim/"+run+"/"
data_out_folder = "../data/data_out/sim/"+run+"/"
#data_out_folder = "../data/data_out/sim_sds/"+run+"/"


q_vals = [0.1, 0.2, 0.4, 0.6, 0.8, 1]
nsamp_vals = [2,5,10, 25, 50, 100, 200, 400, 800]
nsamp_vals = [5, 25, 50, 100, 200, 800]
density_vals = [0.1, 0.22, 0.5, 1, 2, 4.5]
interv_vals = [0.1,0.3,0.5,0.7,0.9,1]
interv_vals = [1, 0.9, 0.7, 0.5, 0.3, 0.1]
kd_vals = [1.0,0.7,0.4,0.2,0.1,0]
n_genes_vals = [10,20,30,40,50,60,70,80,90,100]
noise_combinations = ['n', 'l', 'd', 'c', 'ld', 'ldc']
noise_combinations = ['n', 'd', 'c', 'dc']
dataset_names = ["sim_output_annotated_q_"+str(q)+"_edgeden_2_noise_False" for q in q_vals]
labels = ["q_"+str(q)+"_edgeden_2_noise_False" for q in q_vals]
labels = ['q_0.1_edgeden_2_noise_False_nsamp_'+str(nsamp) for nsamp in nsamp_vals]



if run == 'sample_nr_run_3':
    # sample_nr_run_3
    data_names_array =[
        ['q_0.6_edgeden_0.5_nsamp_'+str(nsamp)+'_noise_n'+'_'+index for index in ['0','1','2','3','4']] 
        for nsamp in nsamp_vals
    ]

if run == 'noise_amp_run_4':
    ## noise_amp_run_4
    data_names_array =[
        ['q_'+str(qval)+'_edgeden_0.5_nsamp_200_noise_n'+'_'+index for index in ['0','1','2','3','4']] 
        for qval in q_vals
    ]

if run == 'density_run_3':
    data_names_array =[
        ['q_0.4_edgeden_'+str(edgeden)+'_nsamp_200_noise_n_'+index for index in ['0','1','2','3','4']] 
        for edgeden in density_vals
    ]

if run == 'techn_noise_run_17':
    ## noise_run
    data_names_array =[
        ['q_0.6_d_10_edgeden_0.5_kd_0.0_nsamp_200_noise_'+noise_str+'_'+index for index in [str(i) for i in range(15)]] 
        for noise_str in noise_combinations
    ]

if run == 'interv_run_1':
    data_names_array = [
        ['q_0.4_edgeden_0.5_nsamp_200_noise_n_interv_'+str(p_interv)+'_'+index for index in ['0','1','2','3','4']] 
        for p_interv in interv_vals
    ]
if run == 'interv_run_2':
    data_names_array = [
        ['q_0.6_edgeden_0.5_kd_0.0_nsamp_200_noise_n_interv_'+str(p_interv)+'_'+index for index in ['0','1','2','3','4']] 
        for p_interv in interv_vals
    ]

if run == 'effect_size_run_1':
    data_names_array = [
        ['q_0.6_edgeden_0.5_kd_'+str(kd)+'_nsamp_200_noise_n_'+index for index in ['0','1','2','3','4']] 
        for kd in kd_vals
    ]
if run =='n_genes_run_1':
    data_names_array = [
        ['q_0.6_d_'+str(n_gene)+'_edgeden_0.5_kd_0.1_nsamp_200_noise_n_'+index for index in ['0','1','2','3','4']] 
        for n_gene in n_genes_vals
    ]



print([arr[0][:-2] for arr in data_names_array])



data_file = data_in_folder + "sim_output_"+data_names_array[0][0]+".h5ad"
adata = sc.read_h5ad(data_file, backed = 'r')
adata
print(adata.obs['perturbation'].value_counts())
perturbed_gene_indices = scpi.adata.convert_perturb_labels_to_onehot(adata)
perturbed_gene_indices = scpi.adata.convert_onehot_to_indices(adata)
print(perturbed_gene_indices[::1000])




# ### 1. Inference

# select split version from: "shuffled", "gene-holdout", "all_train"
split_version = "intervention-proportion" 
store = False

for dataset_names in data_names_array:
    print(dataset_names[-3:])
    # 1. Load Dataset File
    data_files = [data_in_folder + "sim_output_"+name+".h5ad" for name in dataset_names]
    adj_files = [data_in_folder + "graph_"+name+".csv" for name in dataset_names]
    adata_files = [sc.read_h5ad(data_file) for data_file in data_files]
    #adata_files = [file[file.obs['perturbation']!='multiplet'] for file in adata_files]
    adj_mats = [np.loadtxt(file, delimiter = ',') for file in adj_files]
    data_mng = scpi.utils.SimDataManager(dataset_names[0][:-1],adata_files,adj_mats, output_folder=data_out_folder)
    # 2. Split Training / testing Data
    if store:
        data_mng.store_train_test_split(split_version,n_splits=10, test_size = 0.1)
    split_label, split_datasets, gt_adjs = data_mng.get_train_test_splits(split_version,validation=False,gt_adj=True)
    for data in split_datasets: scpi.adata.convert_perturb_labels_to_onehot(data)
    print('split_labels: ',split_label)
    for method_name, implementation in zip([

        "MeanDifference",
    ],[
        MeanDifferenceImp,
    ]):
        adjacency_matrices = []
        for label, data, gt_adj in tqdm(zip(split_label, split_datasets,gt_adjs)):
            print(dataset_names[0][:-2],method_name, label)
            print('validation: ')
            print(data.obs['perturbation'].value_counts())
            out_dir = os.path.join(data_mng.split_ver_folder(split_version)[0],label,method_name)
            #scpi.adata.plot_perturbation_expression(data, non_targeting_only=True, n_genes=15,pert_gene = 'gene-1')
            scpi.utils.shuffled_split_proportion(data)

            # 1. run on train subset and determine optimal cutoff-val on test subset
            imp_instance = implementation(data[data.obs['set']=='train'], verbose= False, output_dir = out_dir)
            imp_instance.convert_data()
            ad_matrix,_ = imp_instance.infer()
            print(ad_matrix)
            cutoff_val = 0.5
            cutoff_val = scpi.eval.find_cutoff(data[data.obs['set']=='test'],ad_matrix, exp = 4, verbose = True)
            # 2. rerun on whole data with determined cutoff
            imp_instance = implementation(data, output_dir = out_dir)
            imp_instance.convert_data()
            ad_matrix,runtime = imp_instance.infer()
            bool_adj = (ad_matrix > cutoff_val).astype(int)
            print('cutoff: ',cutoff_val)
            np.savetxt(os.path.join(out_dir,method_name+'_cutoff.txt'),[cutoff_val])
            print(bool_adj,gt_adj)
            data_mng.store_inference_results([label], [bool_adj],split_version,method_name, plot = True)






