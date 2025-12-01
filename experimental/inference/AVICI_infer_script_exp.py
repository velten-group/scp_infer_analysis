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
#from scp_infer.inference.dcdi import DCDIImp
#from scp_infer.inference.sdcd import SDCDImp
from scp_infer.inference.avici import AVICI_Imp

from read_functions import plot_errorbar, adata_split_holdout,random_adj


# Loading Dataset
n_genes = 40
filename_cite = 'Perturb-CITE-Seq-Co-culture-'+str(n_genes)+'genes-scale_v2'
folder_label = 'Perturb-CITE-Seq-Co-culture-'+str(n_genes)+'genes-scale_v3'

data_in_folder =  "../data/edited/"
data_out_folder = "../data/data_out_git/exp/"+folder_label+"/"

data_file = data_in_folder + filename_cite + ".h5ad"
print(data_file)
adata = sc.read_h5ad(data_file)
adata
print(adata.obs['perturbation'].value_counts()[:10])

interv_array = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]

data_names_array =[
    ['Perturb-CITE-Seq-Co-culture-40genes_interv_'+str(interv_num)+'_'+str(index) for index in range(n_splits)] 
    for interv_num in interv_array
]

print([i[0] for i in data_names_array])

data_file = data_in_folder + "sim_output_"+data_names_array[0][0]+".h5ad"
adata = sc.read_h5ad(data_file, backed = 'r')
print(adata.obs['perturbation'].value_counts())
scpi.adata.convert_perturb_labels_to_onehot(adata)
perturbed_gene_indices = scpi.adata.convert_onehot_to_indices(adata)
print(perturbed_gene_indices[::1000])

# select split version from: "shuffled", "gene-holdout", "all_train"
np.random.seed(seed=0)
split_version = "intervention-proportion" 
store = False


method_name = "AVICI_GRN_run2"
implementation = AVICI_Imp

for dataset_names in data_names_array:
    print(dataset_names)
    # 1. Load Dataset File
    data_files = [data_in_folder + "sim_output_"+name+".h5ad" for name in dataset_names]
    adj_files = [data_in_folder + "graph_"+name+".csv" for name in dataset_names]
    adata_files = [sc.read_h5ad(data_file) for data_file in data_files]
    #adata_files = [file[file.obs['perturbation']!='multiplet'] for file in adata_files]
    adj_mats = [np.loadtxt(file, delimiter = ',') for file in adj_files]
    #data_mng = scpi.utils.SimDataManager(dataset_names[0][:-1],adata_files,adj_mats, output_folder=data_out_folder)
    #ERPLACE WITH EXP
    # 2. Split Training / testing Data
    if store:
        data_mng.store_train_test_split(split_version,n_splits=10, test_size = 0.1)
    split_label, split_datasets, gt_adjs = data_mng.get_train_test_splits(split_version,validation=False,gt_adj=True)
    for data in split_datasets: scpi.adata.convert_perturb_labels_to_onehot(data)
    print('split_labels: ',split_label)

    for label, data, gt_adj in tqdm(zip(split_label, split_datasets,gt_adjs)):
        if undo_log:
            # undo log and verify that all resulting elements are actually integer counts
            data.X = (np.exp(data.X)-1)
            data.X = np.round(data.X,decimals=12)
            if np.sum(np.logical_not(np.equal(np.mod(data.X, 1), 0.0))) != 0:
                raise ValueError('count elements arent integer')
            data.X.astype(int)
        print(dataset_names[0][:-2],method_name, label)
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
            cutoff_val = scpi.eval.find_cutoff(data[data.obs['set']=='test'],ad_matrix, exp = 1, verbose = True)
            # 2. rerun on whole data with determined cutoff
            imp_instance = implementation(data, output_dir = out_dir)
            imp_instance.convert_data()
            ad_matrix,runtime = imp_instance.infer()
            bool_adj = (ad_matrix > cutoff_val).astype(int)
            print('cutoff: ',cutoff_val)
            print(bool_adj,gt_adj)
            data_mng.store_inference_results([label], [bool_adj],split_version,method_name, plot = True)

        elif method_name == "AVICI" or method_name == "AVICI_GRN" or method_name == "AVICI_GRN_run2":
            elif method_name == "AVICI" or method_name == "AVICI_GRN":
            if method_name == "AVICI": 
                model_weights = 'scm-v0'
            else:
                model_weights = 'neurips-grn'
            imp_instance = implementation(data, verbose= True, output_dir = out_dir, model_weights = model_weights)
            scpi.adata.convert_perturb_labels_to_onehot(data)
            imp_instance.convert_data()
            print(np.sum(imp_instance.interv)/np.size(imp_instance.x))
            #print("Infering for split: ",label, " with ", method_name)
            ad_matrix,runtime = imp_instance.infer(file_label = method_name)
            ad_matrix = (ad_matrix>0.5).astype(int)
            adjacency_matrices.append(ad_matrix)
            print(ad_matrix)
            data_mng.store_inference_results([label], [ad_matrix],split_version,method_name, plot = True)
        else:
            imp_instance = implementation(data, verbose= False, output_dir = out_dir)
            imp_instance.convert_data()
            #print("Infering for split: ",label, " with ", method_name)
            print('interv: ',[(interv,len(samp)) for interv, samp in zip(imp_instance.intervention_list,imp_instance.data_matrix)])
            ad_matrix,runtime = imp_instance.infer()
            adjacency_matrices.append(ad_matrix)
            print(ad_matrix)
            print(gt_adj)
            data_mng.store_inference_results([label], [ad_matrix],split_version,method_name, plot = True)