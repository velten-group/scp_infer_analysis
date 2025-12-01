#!/usr/bin/env python
# coding: utf-8
print('starting imports...')
import os, sys
import scanpy as sc
import pandas as pd
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pickle
import shutil
from anndata import AnnData
import argparse

sys.path.append('../scp_infer/src')
import scp_infer as scpi
from scp_infer.inference.gies import GIESImp
from scp_infer.inference.grnboost2 import GRNBoost2Imp
from scp_infer.inference.dcdi import DCDIImp
from scp_infer.inference.avici import AVICI_Imp

from read_functions import plot_errorbar, adata_split_holdout, random_adj, choose_best_loss, sigmoid_simple, sigmoid, sigmoid_function

print('imports finished!')

parser = argparse.ArgumentParser()
parser.add_argument('--test_size', type=str,
                    help='test_size')
parser.add_argument('--split_number', type=str,
                    help='split_number')
parser.add_argument('--method_name', type=str,
                    help='method_name')


args = parser.parse_args()

test_size = float(args.test_size)
split_number = int(args.split_number)
method_name = str(args.method_name)

n_genes = 40

test_size_array = [0.875,0.75,0.5,0.3,0.1]
interv_array = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]

interv = True
if interv:
    dataset_name ='Perturb-CITE-Seq-Co-culture-40genes_interv_'+str(test_size)+'_'+str(split_number)
    
    filename_cite = 'Perturb-CITE-Seq-Co-culture-'+str(n_genes)+'genes-scale'
    folder_label = 'Perturb-CITE-Seq-Co-culture-'+str(n_genes)+'genes-scale'
    split_version = "intervention-proportion" 
else:
    dataset_name ='Perturb-CITE-Seq-Co-culture-61genes_prop_'+str(1-test_size)+'_'+str(split_number)
    filename_cite = 'Perturb-CITE-Seq-Co-culture-'+str(n_genes)+'genes'
    folder_label = 'Perturb-CITE-Seq-Co-culture-'+str(n_genes)+'genes'
    split_version = "shuffled" 


print('filename:   ',filename_cite)

data_in_folder =  "../data/edited/"
data_out_folder = "../data/data_out/exp/"+folder_label+"/"


data_file = data_in_folder + filename_cite + ".h5ad"
print(data_file)
adata = sc.read_h5ad(data_file)
adata
print(adata.obs['perturbation'].value_counts())
#scpi.adata.convert_perturb_labels_to_onehot(adata)
#perturbed_gene_indices = scpi.adata.convert_onehot_to_indices(adata)
#print(perturbed_gene_indices[::1000])



print("test_size: ", test_size)
print("split_number: ", split_number)
print("dataset name: ", dataset_name)
print("method name: ", method_name)




# select split version from: "shuffled", "gene-holdout", "all_train"
store = False
undo_log = False


if method_name == "GIES":
    implementation = GIESImp
if method_name == "AVICI_GRN":
    implementation = AVICI_Imp


# 1. Load Dataset File

# 2. Split Training / testing Data

adata_files = [adata]
data_mng = scpi.utils.ScpiDataManager(adata,dataset_name[:-2], output_folder=data_out_folder)
if store:
    data_mng.store_train_test_split(split_version,n_splits=5, test_size = test_size)
split_label, split_datasets = data_mng.get_train_test_splits(split_version)
for data in split_datasets: scpi.adata.convert_perturb_labels_to_onehot(data)
print('split_labels: ',split_label)
adjacency_matrices = []

label = split_label[split_number]
data = split_datasets[split_number]




print(label)
print(data.obs['set'].value_counts())
data = data[data.obs['set']=='train']
print(data)


if undo_log:
    # undo log and verify that all resulting elements are actually integer counts
    data.X = (np.exp(data.X)-1)
    data.X = np.round(data.X,decimals=12)
    if np.sum(np.logical_not(np.equal(np.mod(data.X, 1), 0.0))) != 0:
        raise ValueError('count elements arent integer')
    data.X.astype(int)
print('validation: ')
print(data.obs['perturbation'].value_counts())
out_dir = os.path.join(data_mng.split_ver_folder(split_version)[0],label,method_name)
#scpi.adata.plot_perturbation_expression(data, non_targeting_only=True, n_genes=15,pert_gene = 'gene-1')
if method_name == "GRNBoost2":
    scpi.utils.shuffled_split_proportion(data)
    # 1. run on train subset and determine optimal cutoff-val on test subset
    imp_instance = implementation(data[data.obs['set']=='train'], verbose= False, output_dir = out_dir)
    imp_instance.convert_data()
    ad_matrix,_ = imp_instance.infer()
    print(ad_matrix)
    #cutoff_val = scpi.eval.find_cutoff(data[data.obs['set']=='test'],ad_matrix, exp = 1, verbose = True)
    cutoff_val = 2
    # 2. rerun on whole data with determined cutoff
    imp_instance = implementation(data, output_dir = out_dir)
    imp_instance.convert_data()
    ad_matrix,runtime = imp_instance.infer()
    bool_adj = (ad_matrix > cutoff_val).astype(int)
    print('cutoff: ',cutoff_val)
    np.savetxt(os.path.join(out_dir,method_name+'_cutoff.txt'),[cutoff_val])
    print(bool_adj)
    data_mng.store_inference_results([label], [bool_adj],split_version,method_name, plot = True)
elif method_name == "AVICI" or method_name == "AVICI_GRN":
    if method_name == "AVICI": 
        model_weights = 'scm-v0'
    else:
        model_weights = 'neurips-grn'
    imp_instance = implementation(data[::2], verbose= True, output_dir = out_dir, model_weights = model_weights)
    scpi.adata.convert_perturb_labels_to_onehot(data)
    imp_instance.convert_data()
    print(np.sum(imp_instance.interv)/np.size(imp_instance.x))
    #print("Infering for split: ",label, " with ", method_name)
    ad_matrix,runtime = imp_instance.infer(file_label = method_name)
    ad_matrix = (ad_matrix>0.5).astype(int)
    adjacency_matrices.append(ad_matrix)
    print(ad_matrix)
    data_mng.store_inference_results([label], [ad_matrix],split_version,method_name, plot = True)
elif method_name == "DCDI":
    imp_instance = implementation(
        data[::10], 
        verbose= True, 
        output_dir = out_dir,
        train_iterations = 10000,
        learning_rate = 10e-2,
        reg_coeff = 10e-1,
    )
    imp_instance.convert_data()
    #print(scpi.adata.value_counts([tuple(i) for i in imp_instance.intervention_mask]))
    print(np.shape(imp_instance.regimes))
    print(np.shape(imp_instance.train_data.dataset))
    print(len(imp_instance.train_data.masks))
    print(np.shape(imp_instance.train_data.regimes))
    #print("Infering for split: ",label, " with ", method_name)
    ad_matrix,runtime = imp_instance.infer()
    adjacency_matrices.append(ad_matrix)
    print(ad_matrix)
    print((ad_matrix > 0.4).astype(int))
    data_mng.store_inference_results([label], [ad_matrix],split_version,method_name, plot = True)
elif method_name == "GIES":
    imp_instance = implementation(data, verbose= False, output_dir = out_dir)
    imp_instance.convert_data()
    #print("Infering for split: ",label, " with ", method_name)
    print('interv: ',[(interv,len(samp)) for interv, samp in zip(imp_instance.intervention_list,imp_instance.data_matrix)])
    ad_matrix,runtime = imp_instance.infer()
    adjacency_matrices.append(ad_matrix)
    print(ad_matrix)
    data_mng.store_inference_results([label], [ad_matrix],split_version,method_name, plot = True)






