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

#sys.path.append(os.getcwd())
#sys.path.append('../')
sys.path.append('../scp_infer/src')
#sys.path.append(os.path.join(os.getcwd(),'../../scp_infer/src'))
import scp_infer as scpi
print('scpi file: ',scpi.__file__)

#from scp_infer.inference.gies import GIESImp
#from scp_infer.inference.grnboost2 import GRNBoost2Imp
from scp_infer.inference.dcdi import DCDIImp
#from scp_infer.inference.avici import AVICI_Imp

from read_functions import *

print('imports finished!')

parser = argparse.ArgumentParser()

parser.add_argument('--dataset', type=str,
                    help='dataset')
parser.add_argument('--test_size', type=str,
                    help='test_size')
parser.add_argument('--split_number', type=str,
                    help='split_number')
#parser.add_argument('--method_name', type=str,
#                    help='method_name')
parser.add_argument('--model', type=str,
                    help='model')
parser.add_argument('--lambda_exp', type=str,
                    help='lambda regularization coeff')
parser.add_argument('--lr_exp', type=str,
                    help='learning rate exponent',default = -3)
parser.add_argument('--n_its', type=str,
                    help='number iterations', default = 1000000)
parser.add_argument('--n_layers', type=str,
                    help='number hidden layers', default = 2)
parser.add_argument('--n_units', type=str,
                    help='number units per leyer', default = 16)
parser.add_argument('--device', type=int,
                    help='torch cuda device to use', default = None)
parser.add_argument('--local_cluster', type=bool,
                    help='whether its running on krikri/marmot', default = False)


args = parser.parse_args()

dataset = str(args.dataset)
test_size = float(args.test_size)
split_number = int(args.split_number)
#method_name = str(args.method_name)
model = str(args.model)
lambda_exp = float(args.lambda_exp)
lambda_reg = 10 ** float(args.lambda_exp)
lr_exp = float(args.lr_exp)
learning_rate = 10 ** int(args.lr_exp)
n_its = int(args.n_its)
n_layers = int(args.n_layers)
n_units = int(args.n_units)
device = args.device
local_cluster = args.local_cluster

print("dataset: ", dataset)
print("test_size: ", test_size)
print("split_number: ", split_number)
#print("method name: ", method_name)
print("model: ", model)
print("lambda exp: ", args.lambda_exp, float(args.lambda_exp))
print("lambda: ", lambda_reg)
print("lr: ", learning_rate)
print("n_its: ", n_its)
print("n_layers: ", n_layers)
print("n_units: ", n_units)
print("device: ", device)
print("local_cluster: ", local_cluster)


interv_data = False
interv_data_2 = True
n_genes = 40


##############################
data_in_folder =  "../data/edited/"
filename_cite = 'Perturb-CITE-Seq-Co-culture-'+str(n_genes)+'genes-scale_v2'
data_file = data_in_folder + filename_cite + ".h5ad"
print(data_file)
adata = sc.read_h5ad(data_file)
adata
print(adata.obs['perturbation'].value_counts())
#scpi.adata.convert_perturb_labels_to_onehot(adata)
#perturbed_gene_indices = scpi.adata.convert_onehot_to_indices(adata)
#print(perturbed_gene_indices[::1000])
###############

##########################
if dataset == 'interv':
    split_version = "intervention-proportion" 
    folder_label = 'Perturb-CITE-Seq-Co-culture-'+str(n_genes)+'genes-scale_v2'
    print('filename:   ',filename_cite)

    
    data_out_folder = "../data/data_out_git/exp/"+folder_label+"/"
    interv_array = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]
    
    dataset_name = 'Perturb-CITE-Seq-Co-culture-40genes_interv_'+str(test_size)+'_'+str(split_number)
elif dataset == 'interv_v2':
    split_version = "gene-holdout-stratified" 
    filename_cite = 'Perturb-CITE-Seq-Co-culture-'+str(n_genes)+'genes-scale_v2'
    folder_label = 'Perturb-CITE-Seq-Co-culture-'+str(n_genes)+'genes-scale_v2_interv'
    print('filename:   ',filename_cite)

    
    if local_cluster:
        data_out_folder = "../../sds-mount/exp/"+folder_label+"/"
    else:
        data_out_folder = "../data/data_out_git/exp/"+folder_label+"/"
    interv_array = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]

    interv_genes_array = list(adata.var_names)
    interv_genes_array.sort()
    gene = interv_genes_array[split_number]
    split_number = 0
    dataset_name = 'Perturb-CITE-Seq-Co-culture-40genes_holdout_'+str(gene)
    print('dataset_name; ',dataset_name)
    test_size = 0.0
else:
    #split_version = "shuffled" 
    #folder_label = 'Perturb-CITE-Seq-Co-culture-'+str(n_genes)+'genes'
    
    #data_out_folder = "../data/data_out/exp_sds/"+folder_label+"/"
    
    #dataset_name ='Perturb-CITE-Seq-Co-culture-61genes_prop_'+str(1-test_size)+'_'+str(split_number)

    split_version = "shuffled" 
    filename_cite = 'Perturb-CITE-Seq-Co-culture-'+str(n_genes)+'genes-scale_v2'
    folder_label = 'Perturb-CITE-Seq-Co-culture-'+str(n_genes)+'genes-scale_v2_subsamp2'
    print('filename:   ',filename_cite)
    
    data_out_folder = "../data/data_out_git/exp/"+folder_label+"/"
    if local_cluster:
        data_out_folder = "../../sds-mount/exp/"+folder_label+"/"
    print('data_out_folder: ',data_out_folder)
    
    dataset_name ='Perturb-CITE-Seq-Co-culture-40genes_prop_'+str(np.round(1-test_size,2))+'_'+str(split_number)

##########################
#split_number = 1
#filename_cite = 'Schraivogel_chr8-sc-scaled-15genes'
#data_out_folder = "../data/data_out/exp_sds/"
#dataset_name ='Schraivogel_chr8-sc-scaled-15genes_1'


if device is not None:
    import torch
    print('setting device to: ', device)
    torch.cuda.set_device(device)

# select split version from: "shuffled", "gene-holdout", "all_train"
store = False

undo_log = False
log_dropout = True
lock_sigmoid = False
use_raw = False
#model = 'local'

if model=='G': 
    output_name = "DCDI_G_lmb_10e"+str(lambda_exp)+"_lr_1e"+str(lr_exp)+"_lay_"+str(n_layers)+"_uni_"+str(n_units)
    print('output name: ',output_name)
    method_name = "DCDI-G"
    implementation = DCDIImp
elif model=='local': 
    output_name = "DCDI_Drop_local_lmb_10e"+str(lambda_exp)+"_lr_1e"+str(lr_exp)+"_lay_"+str(n_layers)+"_uni_"+str(n_units)
    print('output name: ',output_name)
    method_name = "DCDI-Drop"
    implementation = DCDIImp
elif model=='sigmoid': 
    output_name = "DCDI_Drop_sigmoid_v3_lmb_10e"+str(lambda_exp)+"_lr_1e"+str(lr_exp)+"_lay_"+str(n_layers)+"_uni_"+str(n_units)
    print('output name: ',output_name)
    method_name = "DCDI-Drop-sigmoid"
    implementation = DCDIImp
    log_dropout = False
elif model=='sigmoid-fixed': 
    output_name = "DCDI_Drop_sigmoid_fixed_lmb_10e"+str(lambda_exp)+"_lr_1e"+str(lr_exp)+"_lay_"+str(n_layers)+"_uni_"+str(n_units)
    print('output name: ',output_name)
    method_name = "DCDI-Drop-sigmoid-fixed"
    implementation = DCDIImp
    log_dropout = False
    lock_sigmoid = True
elif model=='NB': 
    output_name = "DCDI_NB_lmb_10e"+str(lambda_exp)+"_lr_1e"+str(lr_exp)+"_lay_"+str(n_layers)+"_uni_"+str(n_units)
    print('output name: ',output_name)
    method_name = "DCDI-NB"
    implementation = DCDIImp
    undo_log = True
elif model=='NB-sc': 
    output_name = "DCDI_NB_sc_lmb_10e"+str(lambda_exp)+"_lr_1e"+str(lr_exp)+"_lay_"+str(n_layers)+"_uni_"+str(n_units)
    print('output name: ',output_name)
    method_name = "DCDI-NB-sc"
    implementation = DCDIImp
    undo_log = False # false for interv, true otherwise
    use_raw = True  # true for interv, false otherwise
else:
    print('ERROR: model not accounted for')


# 1. Load Dataset File

# 2. Split Training / testing Data

adata_files = [adata]
data_mng = scpi.utils.ScpiDataManager(adata,dataset_name, output_folder=data_out_folder)    #  [:-2]+'_0'
if store:
    data_mng.store_train_test_split(split_version,n_splits=5, test_size = test_size)
split_label, split_datasets = data_mng.get_train_test_splits(split_version)
#for data in split_datasets: scpi.adata.convert_perturb_labels_to_onehot(data)
print('split_labels: ',split_label)

label = split_label[split_number]
data = split_datasets[split_number]

scpi.adata.convert_perturb_labels_to_onehot(data)


print(label)
print(data.obs['set'].value_counts())
data = data[data.obs['set']=='train']
print('adata-training-set: ',data)


if undo_log:
    #data.X = matrix_undo_log(data.X)
    # undo log and verify that all resulting elements are actually integer counts
    Z,resize_factor = matrix_undo_log(data.X, denormalize=True,return_factor = True)
    print('resize_factor: ',resize_factor[:20])
    if not interv_data:
        data.X = Z
else:
    resize_factor = None
    
print('validation: ')
print(data.obs['perturbation'].value_counts())
out_dir = os.path.join(data_mng.split_ver_folder(split_version)[0],label,output_name)
#scpi.adata.plot_perturbation_expression(data, non_targeting_only=True, n_genes=15,pert_gene = 'gene-1')

# 3. (optional) Load Least-squares-fit of sparsity-mean function

if lock_sigmoid:
    k,b = np.loadtxt(os.path.join(data_mng.split_ver_folder(split_version)[0],label,'sigmoid_params_LS.txt'))
    print('loaded k,b')
    print('k = ',k)
    print('b = ',b)
else:
    b = None
    k = None
    


# 4. Run Inference Algorithm on training sets
imp_instance = implementation(
    data, 
    size_factors = resize_factor,
    verbose= True, 
    output_dir = out_dir,
    train_iterations = n_its,
    learning_rate = learning_rate,
    reg_coeff = lambda_reg,
    model = method_name,
    #num_layers = n_layers,
    #hid_dim = n_units,
    weighted_adjacency = True,
    log_dropout = log_dropout,
    sig_k = k,
    sig_b = b,
    lock_sigmoid = lock_sigmoid,
    use_raw = use_raw,
)
imp_instance.convert_data()

if lock_sigmoid:
    # safety verification
    print('debug verification: lock_s, imp_instance.lock_s,imp_instance.model.lock_s')
    print(lock_sigmoid,imp_instance.lock_sigmoid,imp_instance.model.lock_sigmoid)


#print(scpi.adata.value_counts([tuple(i) for i in imp_instance.intervention_mask]))
#print(np.shape(imp_instance.regimes))
#print(np.shape(imp_instance.train_data.dataset))
#print(len(imp_instance.train_data.masks))
#print(np.shape(imp_instance.train_data.regimes))
#print("Infering for split: ",label, " with ", method_name)
ad_matrix,runtime = imp_instance.infer()

data_mng.store_inference_results([label], [ad_matrix],split_version,method_name, plot = True)
np.save(os.path.join(out_dir, 'DCDI_adj_matrix.npy'),ad_matrix)

print('result: ',ad_matrix)

print('runtime: ',runtime)
try:
    loss = imp_instance.compute_loss()
    print('loss on test set: ',loss)
except:
    print('no loss computed')
print('saving model model_test_save.pkl')
imp_instance.save_model('model_test_save')
print('model saved model_test_save.pkl')
plt.matshow(ad_matrix)
plt.title('DCDI Adj-Matrix')
plt.savefig(os.path.join(out_dir, 'DCDI_adj_matrix.png'))






