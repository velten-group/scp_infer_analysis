#!/usr/bin/env python
# coding: utf-8

# In[1]:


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
import decoupler as dc
from anndata import AnnData
import scipy.stats as stats
import warnings
import torch

from matplotlib.patches import Patch

sys.path.append('../scp_infer/src')
import scp_infer as scpi
from scp_infer.inference.gies import GIESImp
from scp_infer.inference.grnboost2 import GRNBoost2Imp
from scp_infer.inference.dcdi import DCDIImp
from scp_infer.inference.avici import AVICI_Imp
from scp_infer.inference.mean_difference import MeanDifferenceImp

from read_functions import *

from eval_functions import *


# In[2]:




# In[3]:


def sigmoid_simple(x):
  return 1 / (1 + np.exp(-x))


# ## Evaluation
# Do Evaluation of synthetic run results for a) multiple datasets and b) each inference algorithm
# 
# Load the predictions for each method as well as GT and create a few plots which visualize the Results.

# In[4]:


n_genes = 40
dataset_version = 'subsamp_v2'
filename_cite = 'Perturb-CITE-Seq-Co-culture-'+str(n_genes)+'genes-scale_v2'
folder_label = 'Perturb-CITE-Seq-Co-culture-'+str(n_genes)+'genes'

data_in_folder =  "../data/edited/"
data_out_folder = "../data/data_out/exp_sds/"+folder_label+"/"

plot_folder = './plots/exp/shuffled/'

#scpi.adata.convert_perturb_labels_to_onehot(adata)
#perturbed_gene_indices = scpi.adata.convert_onehot_to_indices(adata)
#print(perturbed_gene_indices[::1000])

#test_size_array = [0.1,0.5,0.75,0.875]
#test_size_array = [0.1,0.3,0.5,0.75,0.875]
test_size_array = [0.875,0.75,0.5,0.3,0.1]

split_version = "shuffled" 

data_names_array =[
    ['Perturb-CITE-Seq-Co-culture-61genes_prop_'+str(1-test_size)+'_'+index for index in ['0','1','2','3','4']] 
    for test_size in test_size_array
]

if dataset_version == 'subsamp':
    
    split_version = "intervention-proportion" 
    folder_label = 'Perturb-CITE-Seq-Co-culture-'+str(n_genes)+'genes-scale_v2_subsamp'
    data_out_folder = "../data/data_out_git/exp/"+folder_label+"/"
    test_size_array = [0.9,0.7,0.5,0.3,0.1,0.0]

    data_names_array =[
        ['Perturb-CITE-Seq-Co-culture-40genes_prop_'+str(np.round(1-test_size,2))+'_'+index for index in ['0','1','2','3','4']] 
        for test_size in test_size_array
    ]
    

if dataset_version == 'subsamp_v2':
    
    split_version = "shuffled" 
    folder_label = 'Perturb-CITE-Seq-Co-culture-'+str(n_genes)+'genes-scale_v2_subsamp2'
    data_out_folder = "../data/data_out_git/exp/"+folder_label+"/"
    test_size_array = [0.9,0.7,0.5,0.3,0.1,0.0]

    data_names_array =[
        ['Perturb-CITE-Seq-Co-culture-40genes_prop_'+str(np.round(1-test_size,2))+'_'+index for index in ['0','1','2','3','4']] 
        for test_size in test_size_array
    ]
    

print([i[0] for i in data_names_array][:10])


# In[5]:


data_file = data_in_folder + filename_cite + ".h5ad"
print(data_file)
adata = sc.read_h5ad(data_file)
adata
print(adata.obs['perturbation'].value_counts())
n_obs = adata.n_obs
print('n_obs: ',n_obs)


# This (sequential) inference seems to work well in Jupyter given Datasets that are small enough ( ~ 50 genes, ~ 5000 samples) for GRNBoost2 and GIES but should be done in seperate scripts otherwise.




# In[6]:


#model_name='DCDI-Drop-global'
#model_label='DCDI_Drop_global'

labmda_parameters = [-0.5, 0, 1]               #[0, 1] #[-3, -2, -1.5, -1, -0.5, 0, 1]
lmb_exp_dict = {}
nll_dict = {}
all_nll_dict = {}


# manual parameter selection

# DCDI-G
manual_vals = [0.0,0.0,0.0,0.0,0.0,0.0]
lmb_exp_dict['DCDI-G'] = [[manual_vals[j] for i in range(5)] for j in range(len(manual_vals))]

# DCDI-Drop-local
manual_vals = [0.0,0.0,0.0,0.0,0.0,0.0]
lmb_exp_dict['DCDI-Drop'] = [[manual_vals[j] for i in range(5)] for j in range(len(manual_vals))]

# DCDI-NB
manual_vals = [1.0,1.0,1.0,1.0,1.0]
lmb_exp_dict['DCDI-NB'] = [[manual_vals[j] for i in range(5)] for j in range(len(manual_vals))]

# DCDI-NB-sc
manual_vals = [0.0,0.0,0.0,0.0,0.0,0.0]
#manual_vals = [-0.5,-0.5,-0.5,-0.5,-0.5,-0.5]
lmb_exp_dict['DCDI-NB-sc'] = [[manual_vals[j] for i in range(5)] for j in range(len(manual_vals))]


# DCDI-sigmoid-fixed
manual_vals = [0.0,0.0,0.0,0.0,0.0]
lmb_exp_dict['DCDI-Drop-sigmoid-fixed'] = [[manual_vals[j] for i in range(5)] for j in range(len(manual_vals))]


# In[35]:


# print final parameters and respective NLL-values
for model in [
        'DCDI-G',
        'DCDI-Drop',
        'DCDI-Drop-sigmoid-fixed',
        'DCDI-NB',
]:
    print(model)
    print(lmb_exp_dict[model])
    #print(nll_dict[model])
    #print(all_nll_dict[model_name])


# ## 3. Plotting Results


# ### 2. Loading Inference Results
# Load model predictions and store Prec, Recall, SHD

# In[ ]:


# Load ADJ-Mat, Runtime,...
split_version = "shuffled"

# Declare Model to evaluate and dictionaries to store results in
models = ["GIES","GRNBoost2","MeanDifference","DCDI","DCDI-G","DCDI-Drop",
        "DCDI-Drop-sigmoid","DCDI-Drop-sigmoid-fixed","DCDI-NB","DCDI-NB-sc","AVICI","AVICI_GRN","Bicycle",'random']

# initialize dictionaries
adj_mat_dict = {}
density_vals_dict = {}
runtime_dict = {}
mem_usage_dict = {}
cutoff_dict = {}
wstein_dict = {}
f_o_r_dict = {}

edge_counts_dict = {}
edge_labels = ["TP", "ITP", "ITP_exclusive", "STP", "STP_exclusive", "FP", "FP_exclusive"]
for label in edge_labels:
    edge_counts_dict[label] = {}
    for model in models:
        edge_counts_dict[label][model] = []
        edge_counts_dict[label][model+'_rand'] = []

for diction in [adj_mat_dict,density_vals_dict,runtime_dict,mem_usage_dict,cutoff_dict,wstein_dict,f_o_r_dict]:
    for model in models:
        diction[model] = []
        diction[model+'_rand'] = []

model_name_to_filename = {
        "DCDI-G":               "DCDI_G",
        "DCDI-NB":              "DCDI_NB",
        "DCDI-NB-sc":           "DCDI_NB_sc",
        "DCDI-Drop":            "DCDI_Drop_local",
        "DCDI-Drop-sigmoid":    "DCDI_Drop_sigmoid_v3",
        "DCDI-Drop-sigmoid-fixed":"DCDI_Drop_sigmoid_fixed",
}

transpose= {
    'GRNBoost2':True,
    'GIES':True,
    "MeanDifference": False,
    'DCDI-G':False,
    'DCDI-Drop':False,
    'DCDI-NB-sc':False,
    'AVICI_GRN':False,
    'Bicycle':False,
}


# Load Results and compute Metrics
for i, (test_size, data_names) in enumerate(zip(test_size_array,data_names_array)):
    data_files = [data_in_folder + "sim_output_"+name+".h5ad" for name in data_names]
    #adata_files = [sc.read_h5ad(data_file) for data_file in data_files]
    adata_files = [adata]
    data_mng = scpi.utils.ScpiDataManager(adata,data_names[0], output_folder=data_out_folder)
    eval_mng = scpi.eval.EvalManager(data_mng, replace = False)
    # mean wasserstein vs false omission ratio plot
    
    for model_name in [
        "GIES",
        "GRNBoost2",
        "MeanDifference",
        "DCDI-G",
        #"DCDI-NB",
        "DCDI-NB-sc",
        "DCDI-Drop",
        #"DCDI-Drop-sigmoid",
        #"DCDI-Drop-sigmoid-fixed",
        #"AVICI",
        "AVICI_GRN",
        "Bicycle",
    ]:
        print(model_name)
        split_ver_folder,labels = data_mng.split_ver_folder(split_version)
        print(split_ver_folder,labels)
        split_labels, split_datasets = data_mng.get_train_test_splits(split_version)
        for dataset in split_datasets: rescale_adata(dataset)

        # rescale datasets to scaling from run b
        
        # A. Set Model folder (according to hyperparameter choice) and load respective Adjacency Matrices, runtime, memory usage per model from storage
        if model_name in ["DCDI-Drop","DCDI-Drop-local-cat","DCDI-Drop-global","DCDI-Drop-sigmoid","DCDI-Drop-sigmoid-fixed","DCDI-NB"]:
            filename = model_name_to_filename[model_name]
            print(model_name,' (auto)')
            lmb_exp_vals = lmb_exp_dict[model_name][i]
            adj_matrices = []
            for j, lmb_exp_val in enumerate(lmb_exp_vals):
                print('lmb exp val: ',lmb_exp_val)
                lambda_reg = 10 ** lmb_exp_val
                learning_rate = 10 ** -3
                print('split_label: ',split_labels[j])
                model_folder = filename+"_lmb_10e"+str(float(lmb_exp_val))+"_lr_1e"+str(float(-3))+"_lay_"+str(2)+"_uni_"+str(16)
                adjmat = np.round(np.load(os.path.join(split_ver_folder,split_labels[j],model_folder,'DCDI_adj_matrix.npy')))
                adj_matrices.append(adjmat)
        elif model_name in ["DCDI-G","DCDI-NB-sc"]:
            filename = model_name_to_filename[model_name]
            print(model_name,' (auto)')
            lmb_exp_vals = lmb_exp_dict[model_name][i]
            adj_matrices = []
            for j, lmb_exp_val in enumerate(lmb_exp_vals):
                print('lmb exp val: ',lmb_exp_val)
                lambda_reg = 10 ** lmb_exp_val
                learning_rate = 10 ** -3
                print('split_label: ',split_labels[j])
                model_folder = filename+"_lmb_10e"+str(float(lmb_exp_val))+"_lr_1e"+str(float(-3))+"_lay_"+str(2)+"_uni_"+str(16)
                try:
                    adjmat = np.round(np.load(os.path.join(split_ver_folder,split_labels[j],model_folder,'DCDI_adj_matrix.npy')))
                    adj_matrices.append(adjmat)
                except:
                    adjmat = [np.zeros((40,40)) for i in range(5)]
                    os.makedirs(os.path.join(split_ver_folder,split_labels[j],model_folder),exist_ok=True)
                    np.savetxt(os.path.join(split_ver_folder,split_labels[j],model_folder,model_name+'_time.txt'),[0])
                    np.savetxt(os.path.join(split_ver_folder,split_labels[j],model_folder,model_name+'_memory_usage.txt'),[0])
        elif model_name == "Bicycle":
            adj_matrices = []
            cutoff = 0.25
            for j,label in enumerate(split_labels):
                model_folder = 'Bicycle_lyapunov_0.1'
                adj_mat = np.load(os.path.join(split_ver_folder,label,model_folder,'Bicycle_adj_matrix.npy'))
                #print(np.abs(adj_mat))
                bool_adj = (np.abs(adj_mat) > cutoff).astype(int)
                adj_matrices.append(bool_adj)
        else:
            split_labels, adj_matrices = data_mng.load_inference_results(split_version,model_name, split_labels = split_labels)
            model_folder = model_name
            adj_matrices = [(mat>0.5).astype(int) for mat in adj_matrices]
        if transpose[model_name]: adj_matrices = [mat.T for mat in adj_matrices]
        print(split_labels)
        runtimes = [np.loadtxt(os.path.join(split_ver_folder,label,model_folder,model_name+'_time.txt')).item() for label in split_labels]
        print('runtimes: ',runtimes)
        runtime_dict[model_name].append(runtimes)
        mem_usage = [np.loadtxt(os.path.join(split_ver_folder,label,model_folder,model_name+'_memory_usage.txt')).item() for label in split_labels]
        mem_usage_dict[model_name].append(mem_usage)
        # Wasserstein:
        # old: load results
        #wstein_vals = [eval_mng.load_evaluation_results(
        #    split_version='shuffled',
        #    model_name=model_name,
        #    metric='wasserstein',
        #    split_label = label
        #)['value'].item() for label in split_labels]
        #print('wasserstein distance: ',wstein_vals)
        #new: compute here
        #print(adj_matrices)
        if i==4:
            data = split_datasets[0]
            print(data.obs['set'].value_counts())
            wstein_vals = [np.mean(scpi.eval.evaluate_wasserstein(data[data.obs['set']=='test'],mat)[2]) for data,mat in zip(split_datasets,adj_matrices)]
            wstein_dict[model_name].append(wstein_vals)
            #f_o_r_vals = [np.mean(scpi.eval.evaluate_f_o_r(data[data.obs['set']=='test'],mat)[0]) for data,mat in zip(split_datasets,adj_matrices)]
            #f_o_r_dict[model_name].append(f_o_r_vals)
        else:
            wstein_dict[model_name].append([])
        #if model_name in ["GRNBoost2", "GRNBoost2-c1", "GRNBoost2-c2","GRNBoost2-c3",]:
        #    cutoffs = [np.loadtxt(os.path.join(split_ver_folder,label,model_folder,model_name+'_cutoff.txt')).item() for label in split_labels]
        #    cutoff_dict[model_name].append(cutoffs)

        
        # Add result and random baseline to value dictionaries
        shuffled_adj_matrices = [random_adj(adj) for adj in adj_matrices]
        for model, matrices in zip([model_name, model_name+'_rand'],[adj_matrices, shuffled_adj_matrices]):
            
            dens_vals = [
                np.sum(adj)/np.shape(adj)[0] for adj in matrices
            ]
            
            edge_counts = []
            adj_mat_dict[model].append(matrices)
            density_vals_dict[model].append(dens_vals)
            for label in edge_labels:
                edge_counts_dict[label][model].append([x[label] for x in edge_counts])
print(np.shape(density_vals_dict["GIES"]))
print(np.shape(density_vals_dict["GRNBoost2"]))


# In[ ]:


for model in models:
    print(model)
    for diction in [
        density_vals_dict,
        #adj_mat_dict,
        #runtime_dict,
        wstein_dict,
        #f_o_r_dict,
        #mem_usage_dict
    ]:
        print(diction[model])
        #print('')


# In[ ]:





# ## 3. Make plots of Performance Metrics

# Calculate similarity using overlap index

# ### Comparison to CollecTRI

# In[ ]:


collectri = dc.get_collectri(organism='human', split_complexes=False)
collectri_graph = scpi.eval.colltectri_subgraph(adata.var_names,collectri)


# In[ ]:


#how many TFs are there in the 40 genes?
all_TFs = collectri['source'].unique()
TFs_sub = [gene for gene in adata.var_names if gene in all_TFs]
print('TFs: \t\t',TFs_sub)
print('n_TFs: \t\t',     len(TFs_sub))
print('n_targets: \t', len(collectri_graph['target'].unique()))


# In[ ]:


#print(collectri_graph)
collectri_mat = np.zeros((40,40))

genes = adata.var_names
for i in range(40):
    for j in range(40):
        if genes[i] in collectri_graph['source'].unique():
            if genes [j] in collectri_graph['target'].unique():
                collectri_mat[i,j] = 1
adj_mat_dict['CollecTRI'] = [[collectri_mat for i in range(5)] for j in range(5)]
print(genes)
#print(collectri_graph['source'])
#with np.printoptions(threshold=np.inf):
#    print(collectri_mat)
#print('FOS' in collectri_graph['source'].unique())


# In[ ]:


print([(k, len(wstein_dict[k])) for k in wstein_dict])


# In[ ]:


#CollecTRI WStein:
print(adata.shape)
#rescale_adata(adata)

print(np.mean(adata.X))
#print(adata.X[50])
wstein_collectri = scpi.eval.evaluate_wasserstein(adata,collectri_mat,verbose=False)[2]
print(wstein_collectri)
print('CollecTRI Mean Wasserstein',np.mean(wstein_collectri))


# In[ ]:


# Random Graphs:
n_edges_collectri = int(np.sum(collectri_mat))
print(n_edges_collectri)
# Example usage

adj_matrix = create_random_adjacency_matrix(n_genes, n_edges_collectri)
print("Random Adjacency Matrix:")
print(adj_matrix)
random_adjacencies = [[create_random_adjacency_matrix(n_genes, n_edges_collectri) for i in range(5)] for j in range(5)]
adj_mat_dict['random'] = random_adjacencies
wstein_vals = [[np.mean(scpi.eval.evaluate_wasserstein(data,mat)[2]) for data,mat in zip(split_datasets,mats)]for mats in random_adjacencies]
wstein_dict['random'] = wstein_vals
print(wstein_vals)

#f_o_r_vals = [[np.mean(scpi.eval.evaluate_f_o_r(data[data.obs['set']=='test'],mat)[0]) for data,mat in zip(split_datasets,mats)]for mats in random_adjacencies]
#f_o_r_dict['random'] = f_o_r_vals


# In[ ]:


print(wstein_dict['random'])
print(wstein_dict['AVICI_GRN'])

print('')

print(f_o_r_dict['random'])
print(f_o_r_dict['AVICI_GRN'])


# In[ ]:


# Jaccad-Index Heatmap
from matplotlib import rcParams

model_names = ['GRNBoost2','GIES','DCDI-G','DCDI-Drop','DCDI-NB-sc','AVICI_GRN','Bicycle',"MeanDifference"]
model_labels = ['GRNBoost2','GIES','DCDI-G','DCDI-Drop','DCDI-NB-sc','AVICI_GRN','Bicycle',"MeanDifference"]
Method_labels_all = model_labels+ ['CollecTRI']

GRN_list = [adj_mat_dict[model][-1] for model in model_names] + [[collectri_mat for i in range(5)]]



n_models = len(GRN_list)
jaccard_mat = np.zeros((n_models,n_models))
for i in range(n_models):
    for j in range(n_models):
        jaccard_mat[i,j] = np.mean([jaccard_index(GRN_list[i][k],GRN_list[j][k]) for k in range(5)])

data = pd.DataFrame(jaccard_mat, index=Method_labels_all,columns=Method_labels_all)
sns.heatmap(data, cmap = 'rocket_r', square=True, vmax = 1.0,linewidths=0.0, linecolor="black")
plt.title('Jaccard indices of inferred GRNs between Methods')
plt.tight_layout()
plt.savefig('./plots/exp/Frangieh_'+str(n_genes)+'_jaccard_similarity_v9.png')
plt.savefig('./plots/exp/Frangieh_'+str(n_genes)+'_jaccard_similarity_v9.pdf')
plt.show()


# In[19]:


colors_map = plt.get_cmap('tab10')
print(colors_map(1))
colors = [None for i in range(2)] + ['black' for i in range(3)]+ [None for i in range(10)]
colors = ['tab:blue', 'tab:orange', 'black', 'black', 'black','tab:green','tab:purple', 'tab:red', 'tab:brown', 'tab:pink', 'tab:gray', 'tab:olive', 'tab:cyan', ]
markers = ['o' for i in range(2)] + ['o', 's', '^',] + ['o' for i in range(10)]


# In[26]:


# F-Score to GT
beta = 0.5
Method_names = model_names +['random']


n_models = len(Method_names)
precisions = []
recalls = []
f_scores = []


for i,model in enumerate(Method_names):
    #print(model)
    gt_mat = collectri_mat
    matrices = adj_mat_dict[model][-2]
    prec_vals = [
        scpi.eval.precision(gt_mat, adj) for adj in matrices
    ]
    rec_vals = [
        scpi.eval.recall(gt_mat, adj) for adj in matrices
    ]
    f_beta_vals = [
        f_score(precision,recall,beta) for precision,recall in zip(prec_vals,rec_vals)
    ]
    print(model,': \t',f_beta_vals)
    precisions.append(prec_vals)
    recalls.append(rec_vals)
    f_scores.append(f_beta_vals)


# nice-looking boxplot:
##### Set style options here #####
sns.set_style("ticks")  # "white","dark","darkgrid","ticks"
boxprops = dict(linestyle='-', linewidth=1.5, color='black',facecolor='lightblue')
flierprops = dict(marker='o', markersize=1,
                  linestyle='none')
whiskerprops = dict(color='black')
capprops = dict(color='black')
medianprops = dict(linewidth=1.5, linestyle='-', color='orange')

fig, ax = plt.subplots()
ax.boxplot(f_scores,labels=Method_names, notch=False, boxprops=boxprops, whiskerprops=whiskerprops,capprops=capprops, flierprops=flierprops, medianprops=medianprops,showmeans=False,patch_artist=True) 

plt.vlines(np.arange(len(f_scores))+0.5,0,0.19, color='grey',linestyle='dotted')
plt.xticks(rotation=45)

ax.set_title(r'$F_{0.5}$-scores with respect to CollecTRI Dataset')
#plt.savefig('./plots/exp/Frangieh_40_CollecTRI-F-score_v4.png')
#plt.savefig('./plots/exp/Frangieh_40_CollecTRI-F-score_v4.pdf')
plt.show()


# Errorbar plot - precision v recall
fig,ax = plt.subplots(figsize=(5,4))
for i,model in enumerate(Method_names):
    prec_vals = precisions[i]
    rec_vals = recalls[i]

    mean_prec = np.mean(prec_vals)
    std_prec = np.std(prec_vals)/np.sqrt(len(prec_vals))
    mean_rec = np.mean(rec_vals)
    std_rec = np.std(rec_vals)/np.sqrt(len(rec_vals))
    ax.errorbar(mean_rec,mean_prec,xerr=std_rec,yerr=std_prec,label = model,marker=markers[i],capsize=2,color=colors[i])
lgd = ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
plt.grid()

ax.set_xlabel('Recall', fontsize = 13)
ax.set_ylabel('Precision', fontsize = 13)
#ax.set_title('Precision and Recall of inferred Edges to CollecTRI GRN')
plt.savefig('./plots/exp/Frangieh_'+str(n_genes)+'_CollecTRI_recall-prec_v10.png', bbox_inches='tight')
plt.savefig('./plots/exp/Frangieh_'+str(n_genes)+'_CollecTRI_recall-prec_v10.pdf', bbox_inches='tight')
plt.show()


# ### Stability

# In[51]:


mat1 = [[1,1,1],[1,1,1],[0,0,0]]
mat2 = [[1,1,1],[1,1,1],[1,1,1]]
fig1, ax1 = plt.subplots()
import matplotlib

model_names = [
    'GRNBoost2',
    'GIES',
    'AVICI_GRN',
    'Bicycle',
    'DCDI-G',
    'DCDI-Drop',
    #'DCDI-Drop-sigmoid-fixed',
    #'DCDI-NB',
    #'DCDI-NB-sc',
    "MeanDifference",
]
model_labels = [
    'GRNBoost2',
    'GIES',
    'AVICI_GRN',
    'Bicycle',
    'DCDI-G',
    'DCDI-Drop',
    #'DCDI-sigmoid-fixed',
    #'DCDI-NB',
    #'DCDI-NB-sc',
    "MeanDifference",
]
Method_labels_all = model_labels+ ['CollecTRI']




GRN_list = [adj_mat_dict[model][-1] for model in model_names] + [[collectri_mat for i in range(5)]]

from matplotlib.ticker import NullFormatter

for model in model_names:
    print(model)
    print(len(adj_mat_dict[model]),[len(i) for i in adj_mat_dict[model]])
    
    overlap_array = overlap_consistency(adj_mat_dict[model])
    #overlap_array2 = overlap_consistency(adj_mat_dict['GIES'])
    print(np.shape(overlap_array))
    x_vals = [0.125,0.25,0.5,0.7,0.9,1.0]
    samples = np.round(n_obs*np.array(x_vals))
    #print(samples)
    
    means = np.mean(overlap_array,axis=1)
    error = np.std(overlap_array,axis=1)/np.sqrt(5)
    
    #means2 = np.mean(overlap_array2,axis=1)
    #error2 = np.std(overlap_array2,axis=1)/np.sqrt(25)
    print(np.shape(means))
    print(means)
    print(error)
    ax1.errorbar(samples,means,yerr=error,label=model,marker='.', capsize=2)
#plt.errorbar(x_vals,means2,yerr=error2)
ax1.set_ylim((0,1))
#plt.xticklabels(['0.125','0.25','0.5','0.7','0.9'])
plt.legend()
plt.title('Stability of inferred GRN under shuffled and sub-sampled Data')
ax1.set_xlabel('number of samples utilized (obs. + interv.)')
#ax1.set_xscale('log')
ax1.set_ylabel('jaccard idx (to complete data)')
#plt.grid()


#ax1.xaxis.set_major_formatter(NullFormatter())
#ax1.xaxis.set_minor_formatter(NullFormatter())
ax1.set_xticks(samples)
plt.savefig('./plots/exp/Frangieh_'+str(n_genes)+'_subsample_overlap_v12.png')
plt.savefig('./plots/exp/Frangieh_'+str(n_genes)+'_subsample_overlap_v12.pdf')
plt.show()


# In[ ]:





# ### Wasserstein-Distance

# In[25]:


model_names = [
    'GRNBoost2',
    'GIES',
    'DCDI-G',
    'DCDI-Drop',
    #'DCDI-Drop-sigmoid-fixed',
    #'DCDI-NB',
    'DCDI-NB-sc',
    'AVICI_GRN',
    'Bicycle',
    "MeanDifference",
]

model_labels = [
    'GRNBoost2',
    'GIES',
    'DCDI-G',
    'DCDI-Drop',
    #'DCDI-sigmoid-fixed',
    #'DCDI-NB',
    'DCDI-NB-sc',
    'AVICI_GRN',
    'Bicycle',
    "MeanDifference",
]


if False:
    for model in model_names + ['random']:
        wstein_vals = wstein_dict[model]
        means = np.mean(wstein_vals,axis=1)
        error = np.std(wstein_vals,axis=1)/np.sqrt(5)
    
        plt.errorbar(x_vals,means,yerr=error,marker='.',capsize=1.5,label=model)
    #plt.errorbar(x_vals,means2,yerr=error2)
    plt.ylim((0,1))
    plt.xticks(x_vals)
    plt.hlines(np.mean(wstein_collectri),0,1,color='grey',linestyle=':', label = 'CollecTRI')
    #plt.xticklabels(['0.125','0.25','0.5','0.7','0.9'])
    plt.legend()
    plt.title('W-Stein Distance of inferred GRN under sub-sampled data')
    plt.xlabel('portion of samples utilized')
    plt.ylabel('mean Wstein Distance')
    plt.xlim((0.1,0.925))
    plt.savefig('./plots/exp/Frangieh_'+str(n_genes)+'_subsample_wstein_v9.png')
    plt.savefig('./plots/exp/Frangieh_'+str(n_genes)+'_subsample_wstein_v9.pdf')
    plt.show()


model_names_all = model_names +['random']
model_labels_all = model_labels +['random']
fig,ax = plt.subplots(figsize=(5,4))
for i,model in enumerate(model_names_all):
    print(model)
    print(wstein_dict[model])
    wstein_vals = wstein_dict[model][-2]
    mats = adj_mat_dict[model][-2]
    n_edges = [np.sum(mat) for mat in mats]

    mean_wstein = np.mean(wstein_vals)
    std_wstein = np.std(wstein_vals)
    mean_edges = np.mean(n_edges)
    std_edges = np.std(n_edges)
    ax.errorbar(mean_edges,mean_wstein,xerr=std_edges,yerr=std_wstein,label = model_labels_all[i],marker=markers[i],color=colors[i],capsize=2)

n_edges_collectri = np.sum(collectri_mat)

ax.errorbar(n_edges_collectri,np.mean(wstein_collectri),marker='o',label='CollecTRI',color='tab:pink')
lgd = ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))

#plt.legend()
ax.grid()

ax.set_xlabel('number of Edges', fontsize = 13)
ax.set_ylabel('mean Wstein Distance', fontsize = 13)
#ax.set_title('Wasserstein Distance vs Nr. of inferred Edges')

#plt.tight_layout()
plt.savefig('./plots/exp/Frangieh_'+str(n_genes)+'_edges_wstein_run2_v18.png', bbox_inches='tight')
plt.savefig('./plots/exp/Frangieh_'+str(n_genes)+'_edges_wstein_run2_v18.pdf', bbox_inches='tight')
plt.show()


# In[53]:


import warnings
# weighed Wasserstein distance:
# gene means:
mean_expres = adata.X.mean(axis=0)
# wstein matrix of adata:


# get DE scores of each gene under each perturbation
genes = adata.var_names
DE_measures = pd.DataFrame(columns=['perturbation','gene','wasserstein','z-score','pval','logfoldchanges'], dtype=float)

adata.obs['perturbation_group'] = adata.obs['perturbation']
adata.obs['perturbation_group'] = adata.obs['perturbation_group'].astype(
    'category')
key = 'rank_genes_perturbations'
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    sc.tl.rank_genes_groups(
        adata, groupby='perturbation_group', method='t-test', key_added=key, reference='non-targeting')
i = 0
for perturbation in genes:
    results_df = sc.get.rank_genes_groups_df(adata, group=perturbation,key=key)
    results_df['to_keep'] = results_df['pvals_adj'] < 0.05
    for target_gene in genes:
        target_idx = adata.var.index.get_loc(target_gene)
        target_data = adata[adata.obs['perturbation'] == perturbation].X[:, target_idx]
        unpert_data = adata[adata.obs['perturbation'] == 'non-targeting'].X[:, target_idx]
        wstein = stats.wasserstein_distance(target_data, unpert_data)
        zscore = results_df['scores'][results_df['names'] == target_gene].values[0]
        #print(zscore)
        pval = results_df['pvals_adj'][results_df['names'] == target_gene].values[0]
        logfoldchanges = results_df['logfoldchanges'][results_df['names'] == target_gene].values[0]
        #DE_measures = DE_measures.append({'perturbation':perturbation, 'gene':target_gene, 'wasserstein':wstein, 'z-score':zscore, 'pval':pval}, ignore_index=True)
        DE_measures.loc[i] = [perturbation, target_gene, wstein, zscore, pval,logfoldchanges]
        i += 1

# get matrix scores
wstein_mat = DE_measures.pivot(index='perturbation', columns='gene', values='wasserstein').to_numpy().T
wstein_mat_weighed = [row/(mean+1) for row, mean in zip(wstein_mat,mean_expres)]
zscore_mat = np.abs(DE_measures.pivot(index='perturbation', columns='gene', values='z-score').to_numpy().T)
lfc_mat = np.abs(DE_measures.pivot(index='perturbation', columns='gene', values='logfoldchanges').to_numpy().T)
fc_mat = np.exp(lfc_mat)

# plot new score values
model_names_all = model_names +['random']
model_labels_all = model_labels +['random']
for score_mat,score in zip([wstein_mat_weighed,zscore_mat,lfc_mat,fc_mat],["Weighed-Wstein","z-score",'logFCs','FCs']):
    fig,ax = plt.subplots(1, 1)
    for i,model in enumerate(model_names_all):
        mats = adj_mat_dict[model][-1]
        n_edges = [np.sum(mat) for mat in mats]
        filtered_score_mats = [np.multiply(score_mat, mat) for mat in mats]
        wstein_vals = [np.mean(mat[mat != 0]) for mat in filtered_score_mats]
    
        mean_wstein = np.mean(wstein_vals)
        #print(model,wstein_vals)
        std_wstein = np.std(wstein_vals)
        mean_edges = np.mean(n_edges)
        std_edges = np.std(n_edges)
        ax.errorbar(mean_edges,mean_wstein,xerr=std_edges,yerr=std_wstein,label = model_labels_all[i],marker=markers[i],color=colors[i],capsize=2)
    
    n_edges_collectri = np.sum(collectri_mat)
    
    ax.plot(n_edges_collectri,np.mean(wstein_collectri),'o',label='CollecTRI')
    lgd = ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    
    #plt.legend()
    ax.grid()
    
    ax.set_xlabel('number of Edges')
    ax.set_ylabel('mean '+score)
    ax.set_title(score+' vs Nr. of inferred Edges')
    plt.savefig('./plots/exp/Frangieh_'+str(n_genes)+'_edges_'+score+'_v16.png', bbox_inches='tight')
    plt.savefig('./plots/exp/Frangieh_'+str(n_genes)+'_edges_'+score+'_v16.pdf', bbox_inches='tight')
    plt.show()


# In[29]:





# Runtime:
x_vals = [0.125,0.25,0.5,0.7,0.9]
samples = np.round(n_obs*np.array(x_vals))

colors_ebar = ['tab:blue', 'tab:orange', 'tab:green', 'tab:purple', 'tab:red', 'tab:brown', 'tab:pink', 'tab:gray', 'tab:olive', 'tab:cyan', ]

# Runtime
title = "Runtime (single Inference) over Number of Features"
xlabel = r"Number of Samples utilized"
ylabel = "Runtime (s)"
filename = './plots/exp/Frangieh_'+str(n_genes)+'_feat_runtime_v2.png'
#plot_errorbar(samples, runtime_dict, model_names, colors = colors_ebar, 
#              filename = filename, xlabel = xlabel, ylabel = ylabel, title = title, x_log = False, y_log=True,SE=False,legend_outside=True)


# ## Gene Set Tests

# In[30]:


import numpy as np
import random
import networkx as nx

def read_gmt(file):
    gene_sets = {}
    with open(file) as f:
        for line in f:
            line = line.strip().split("\t")
            gene_sets[line[0]] = line[2:]
    return gene_sets

def gene_set_filter(gene_names, gene_sets):
    """filter genes that are actually used out of gene sets"""
    gene_sets_filtered = {}
    for key,gene_set in gene_sets.items():
        filtered = [value for value in gene_names if value in gene_set]
        if len(filtered)>1: gene_sets_filtered[key] = filtered 
    return gene_sets_filtered

def gene_set_overlap(grn, gene_names, gene_sets):
    """count how many of the gene pairs in the GRN match to genes in the same gene set"""
    # 1. get the gene pairs in the GRN
    graph = nx.from_numpy_array(grn, create_using=nx.DiGraph)
    undirected_graph = graph.to_undirected()
    gene_pairs = list(undirected_graph.edges())
    gene_pair_names = [(gene_names[i], gene_names[j]) for i, j in gene_pairs]
    # 2. for each pair, check if they are in the same gene set
    n_matches = 0
    n_pairs = len(gene_pairs)
    for pair in gene_pair_names:
        for gene_set in gene_sets.values():
            if pair[0] in gene_set and pair[1] in gene_set:
                n_matches += 1
                break
        
    return n_matches, n_pairs

def hallmark_overlap(grn,gene_names,filename = 'etc/h.all.v2024.1.Hs.symbols.gmt'):
    gene_sets = read_gmt(filename)
    return gene_set_overlap(grn, gene_names, gene_sets)

def gene_set_to_adjacency(gene_names,gene_sets):
    adjacency_mat = np.zeros((len(gene_names),len(gene_names)))
    for key,gene_set in gene_sets.items():
        for i in range(len(gene_set)):
            for j in range(i):
                idx_1 = gene_names.index(gene_set[i])
                idx_2 = gene_names.index(gene_set[j])
                adjacency_mat[idx_1][idx_2]=1
                #adjacency_mat[idx_2][idx_1]=1
    return adjacency_mat


# In[31]:


gene_sets = read_gmt('etc/h.all.v2024.1.Hs.symbols.gmt')
gene_names = list(adata.var_names)
gsf = gene_set_filter(gene_names, gene_sets)
print(gsf)
print(len(gsf))
print(sum([len(gsf[x]) for x in gsf if isinstance(gsf[x], list)])/len(gsf))


# In[33]:


# Gene Set overlap
gene_names = list(adata.var_names)
#print('genes: ',gene_names)
#print(adj_mat_dict['DCDI-Drop'][-1][0])
#print(hallmark_overlap(adj_mat_dict['GIES'][-1][0],gene_names))

#total number of edges:
full_mat = np.ones((40,40))-np.eye(40)
print(gene_set_overlap(full_mat,gene_names,gsf))

#for model in ['AVICI_GRN','GRNBoost2','GIES','DCDI-Drop','Bicycle','random']:
#    print(model)
#    print(np.mean([hallmark_overlap(adj_mat_dict[model][-1][i],gene_names) for i in range(5)]))

Method_names = ['GRNBoost2','GIES','DCDI-G','DCDI-Drop','DCDI-NB-sc','AVICI_GRN','Bicycle',"MeanDifference",'random','CollecTRI']

n_models = len(Method_names)
precsions = []

for i,model in enumerate(Method_names):
    #overlap_vals = [hallmark_overlap(adj_mat_dict[model][-1][j],gene_names) for j in range(5)]
    precision_vals = []
    jaccard_vals = []
    for j in range (5):
        n_matches, n_pairs = gene_set_overlap(adj_mat_dict[model][-1][j],gene_names,gsf)       
        precision_vals.append(n_matches/n_pairs)
    #precsion_vals = 
    print(model,': \t',precision_vals)
    precsions.append(precision_vals)

# nice-looking boxplot:
##### Set style options here #####
sns.set_style("ticks")  # "white","dark","darkgrid","ticks"
boxprops = dict(linestyle='-', linewidth=1.5, color='black',facecolor='lightblue')
flierprops = dict(marker='o', markersize=1,
                  linestyle='none')
whiskerprops = dict(color='black')
capprops = dict(color='black')
medianprops = dict(linewidth=1.5, linestyle='-', color='orange')

fig, ax = plt.subplots()
ax.boxplot(precsions,labels=Method_names, notch=False, boxprops=boxprops, whiskerprops=whiskerprops,capprops=capprops, flierprops=flierprops, medianprops=medianprops,showmeans=False,patch_artist=True) 

plt.vlines(np.arange(len(precsions))+0.5,0.1,1.0, color='grey',linestyle='dotted')
plt.xticks(rotation=45)

ax.set_ylabel('Precision of inferred gene pairs to GS')
ax.set_title(r'Gene-pair precision to Hallmark 50 Gene Sets')
plt.tight_layout()
plt.savefig('./plots/exp/Frengieh_40_GSO_v4_run2.png')
plt.savefig('./plots/exp/Frengieh_40_GSO_v4_run2.pdf')
plt.show()


# ### Gene Set overlap

# In[35]:


# Gene Set overlap - as adjacency matrices
gene_names = list(adata.var_names)
beta = 0.5

#total number of edges:
full_mat = np.ones((40,40))-np.eye(40)
print(gene_set_overlap(full_mat,gene_names,gsf))

#for model in ['AVICI_GRN','GRNBoost2','GIES','DCDI-Drop','Bicycle','random']:
#    print(model)
#    print(np.mean([hallmark_overlap(adj_mat_dict[model][-1][i],gene_names) for i in range(5)]))


Method_names = ['GRNBoost2','GIES','DCDI-G','DCDI-Drop','DCDI-NB-sc','AVICI_GRN','Bicycle',"MeanDifference",'random','CollecTRI']
Method_names = model_names+['random','CollecTRI']


n_models = len(Method_names)
precisions = []
recalls = []
jaccards = []
f_betas = []

gene_set_adjacency = gene_set_to_adjacency(gene_names,gsf)
print(np.sum(gene_set_adjacency))
#plt.matshow(gene_set_adjacency)
#plt.show()

for i,model in enumerate(Method_names):
    print(model)
    #overlap_vals = [hallmark_overlap(adj_mat_dict[model][-1][j],gene_names) for j in range(5)]
    precision_vals = []
    recall_vals = []
    jaccard_vals = []
    f_beta_vals = []
    for j in range (5):
        model_mat = np.array(adj_mat_dict[model][-1][j])
        model_mat = np.clip(np.tril(model_mat + model_mat.T),0,1)
        
        prec_val = scpi.eval.precision(gene_set_adjacency, model_mat)
        rec_val = scpi.eval.recall(gene_set_adjacency, model_mat)
        #print(prec_val)
        precision_vals.append(prec_val)
        recall_vals.append(rec_val)
        jaccard_val = jaccard_index(gene_set_adjacency,model_mat)
        jaccard_vals.append(jaccard_val)
        f_beta_vals.append(f_score(prec_val,rec_val,beta))
        #print(model_mat)
    #cax = plt.matshow(model_mat+gene_set_adjacency*0.3)
    #plt.colorbar(cax)
    #plt.title(model)
    #plt.show()
    #print(precision_vals)
    print(recall_vals)
    precisions.append(precision_vals)
    recalls.append(recall_vals)
    jaccards.append(jaccard_vals)
    f_betas.append(f_beta_vals)
        
# nice-looking boxplot:
##### Set style options here #####
sns.set_style("ticks")  # "white","dark","darkgrid","ticks"
boxprops = dict(linestyle='-', linewidth=1.5, color='black',facecolor='lightblue')
flierprops = dict(marker='o', markersize=1,
                  linestyle='none')
whiskerprops = dict(color='black')
capprops = dict(color='black')
medianprops = dict(linewidth=1.5, linestyle='-', color='orange')

# Precision Boxplot
fig, ax = plt.subplots()
ax.boxplot(precisions,labels=Method_names, notch=False, boxprops=boxprops, whiskerprops=whiskerprops,capprops=capprops, flierprops=flierprops, medianprops=medianprops,showmeans=False,patch_artist=True) 

plt.vlines(np.arange(len(precisions))+0.5,0.1,1.0, color='grey',linestyle='dotted')
plt.xticks(rotation=45)

ax.set_ylabel('Precision of inferred gene pairs to GS')
ax.set_title(r'Gene-pair precision to Hallmark 50 Gene Sets')
plt.tight_layout()
plt.savefig('./plots/exp/Frengieh_40_GSO_precision_v5_run2.png')
plt.savefig('./plots/exp/Frengieh_40_GSO_precision_v5_run2.pdf')
plt.show()

# Recall Boxplot
fig, ax = plt.subplots()
ax.boxplot(precisions,labels=Method_names, notch=False, boxprops=boxprops, whiskerprops=whiskerprops,capprops=capprops, flierprops=flierprops, medianprops=medianprops,showmeans=False,patch_artist=True) 

plt.vlines(np.arange(len(precisions))+0.5,0.1,1.0, color='grey',linestyle='dotted')
plt.xticks(rotation=45)

ax.set_ylabel('Recall of inferred gene pairs to GS')
ax.set_title(r'Gene-pair precision to Hallmark 50 Gene Sets')
plt.tight_layout()
plt.savefig('./plots/exp/Frengieh_40_GSO_recall_v5_run2.png')
plt.savefig('./plots/exp/Frengieh_40_GSO_recall_v5_run2.pdf')
plt.show()

# F-beta Boxplot
fig, ax = plt.subplots()
ax.boxplot(f_betas,labels=Method_names, notch=False, boxprops=boxprops, whiskerprops=whiskerprops,capprops=capprops, flierprops=flierprops, medianprops=medianprops,showmeans=False,patch_artist=True) 

plt.vlines(np.arange(len(f_betas))+0.5,0.01,np.max(f_betas), color='grey',linestyle='dotted')
plt.xticks(rotation=45)

ax.set_ylabel('$F_{0.5}$-score of inferred gene pairs to GS')
ax.set_title(r'Gene-pair $F_{0.5}$-score to Hallmark 50 Gene Sets')
plt.tight_layout()
plt.savefig('./plots/exp/Frengieh_40_GSO_F0.5_v5_run2.png')
plt.savefig('./plots/exp/Frengieh_40_GSO_F0.5_v5_run2.pdf')
plt.show()

# Errorbar plot - precision v recall

plt.rcParams["figure.figsize"] = (5,4)

title  = 'Precision and Recall of inferred Edges to Gene Sets'
ylabel = 'Precision'
xlabel = 'Recall'
filename = './plots/exp/Frangieh_'+str(n_genes)+'_GSO_recall-prec_v5_run2.png'
plot_scatter_error(recalls,precisions,Method_names,filename = filename, xlabel = xlabel, ylabel = ylabel, 
                       title = title, markers=markers, colors=colors,figsize=(6,4))



# ## TP/FP Tests

# In[52]:


# TP/FP tests
def get_DE_expression_matrix(adata, score = 'z-score', test='t-test'):
    """ 
    Returns a matrix with the DE scores for each gene under each perturbation.
    """
    genes = adata.var_names
    perturbed_genes = adata.var_names[adata.var['gene_perturbed']]
    DE_measures = pd.DataFrame(columns=['perturbation','gene','wasserstein','z-score','pval','logfoldchanges'], dtype=float)

    adata.obs['perturbation_group'] = adata.obs['perturbation']
    adata.obs['perturbation_group'] = adata.obs['perturbation_group'].astype('category')
    key = 'rank_genes_perturbations'
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc.tl.rank_genes_groups(adata, groupby='perturbation_group', method=test, key_added=key, reference='non-targeting')
    i = 0

    for perturbation in perturbed_genes:
        results_df = sc.get.rank_genes_groups_df(adata, group=perturbation,key=key)
        for target_gene in genes:
            target_idx = adata.var.index.get_loc(target_gene)
            target_data = adata[adata.obs['perturbation'] == perturbation].X[:, target_idx]
            unpert_data = adata[adata.obs['perturbation'] == 'non-targeting'].X[:, target_idx]
            wstein = stats.wasserstein_distance(target_data, unpert_data)
            zscore = results_df['scores'][results_df['names'] == target_gene].values[0]
            pval = results_df['pvals_adj'][results_df['names'] == target_gene].values[0]
            logfoldchanges = results_df['logfoldchanges'][results_df['names'] == target_gene].values[0]
            DE_measures.loc[i] = [perturbation, target_gene, wstein, zscore, pval,logfoldchanges]
            i += 1

    score_mat = DE_measures.pivot(index='perturbation', columns='gene', values=score)
    return score_mat


def transitive_reduction(G: nx.DiGraph):
    """
    Compute the transitive reduction of a directed graph G.
    The transitive reduction of a directed graph is the smallest graph that has the same reachability relation as G.
    """
    # Create a copy of the original graph to avoid modifying it
    G_reduced = G.copy()

    # Iterate over all edges in the graph
    for u, v in list(G.edges()):
        # Check if there is a path from u to v through any other node
        for w in list(G.nodes()):
            if w != u and w != v and G.has_edge(u, w) and G.has_edge(w, v):
                # If such a path exists, remove the edge (u, v)
                G_reduced.remove_edge(u, v)
                break

    return G_reduced

def complete_with_indirect_edges(adjacency_matrix,n_iterations=2):
    """
    Complete the adjacency matrix with indirect edges by adding multiplication of the adjacency matrix with itself.
    """
    adjacency_matrix_original = np.array(adjacency_matrix)
    adjacency_matrix_step = np.array(adjacency_matrix)
    for i in range(n_iterations):
        adjacency_matrix_step = adjacency_matrix_original + np.dot(adjacency_matrix_original, adjacency_matrix_step)
        adjacency_matrix_step[adjacency_matrix_step > 0.5] = 1
    
    return adjacency_matrix_step

    

def plot_adjacency_matrix(adjacency_matrix, ax, title, xlabel = 'genes', ylabel = 'perturbations', filename = None):
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    sns.heatmap(adjacency_matrix, ax=ax, cbar=False,linewidths = 1, linecolor = 'gray', cmap='gray',vmin=-0.4,vmax=1,square=True, xticklabels=adata.var_names, yticklabels=adata.var_names)
    ax.set_title(title, fontsize=20)
    ax.set_xlabel(xlabel, fontsize=15)
    ax.set_ylabel(ylabel, fontsize=15)
    #ax.set_xticks(adata.var_names, fontsize=10)
    #ax.set_yticks(adata.var_names, fontsize=10)
    if filename is not None:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()


# get test data

#adata_files = [sc.read_h5ad(data_file) for data_file in data_files]
adata_files = [adata]
data_mng = scpi.utils.ScpiDataManager(adata,data_names_array[-2][0], output_folder=data_out_folder)
eval_mng = scpi.eval.EvalManager(data_mng, replace = False)
# mean wasserstein vs false omission ratio plot


split_ver_folder,labels = data_mng.split_ver_folder(split_version)
print(split_ver_folder,labels)
split_labels, split_datasets = data_mng.get_train_test_splits(split_version)
adata_test = split_datasets[0]
adata_test = adata_test[adata_test.obs['set']=='test']
print(adata_test.n_obs)

# exclude low-quality genes (mean expression)?
#print(np.mean(adata.layers['counts'],axis=0)>0.1)
#large_mean = np.mean(adata.layers['counts'],axis=0)>0.1

# get the pvalues
p_values = get_DE_expression_matrix(adata, score='pval').to_numpy()



# In[53]:


# perform multiple testing adjustment
from statsmodels.stats.multitest import multipletests
# Flatten the p-value matrix
pvals_flat = p_values.flatten()
print("rejected(naive): ",np.sum(pvals_flat<0.05))
# Apply FDR-BH correction
rejected, pvals_corrected, _, _ = multipletests(pvals_flat, alpha=0.1, method='fdr_bh')
# Reshape results to original shape
pvals_corrected_2d = pvals_corrected.reshape(p_values.shape)

print("rejected: ",np.sum(rejected))
print("pvals_corrected 0.05: ",np.sum(pvals_corrected<0.05))
print("pvals_corrected 0.1: ",np.sum(pvals_corrected<0.1))

# get matrix if p_values is below the threshold
threshold = 0.1
significant_pairs = (pvals_corrected_2d < threshold).astype(int)
# remove diagonal
np.fill_diagonal(significant_pairs, 0)
# remove-low-exp genes
#mask_mat = [large_mean for i in range(40)]
#significant_pairs = significant_pairs*mask_mat



# plot the significant pairs
print('n_edges: ',np.sum(significant_pairs))

fig, ax = plt.subplots(1, 1, figsize=(5, 5))
filename = plot_folder + 'DE_edges_pertGT_.pdf'
plot_adjacency_matrix(significant_pairs, ax, 'significant DE pairs', xlabel = 'genes', ylabel = 'perturbations', filename = filename)


# In[54]:


for model in model_names:
    print(model)
    try:
        adj_mat = adj_mat_dict[model][-1][0]
        if transpose[model]: adj_mat=adj_mat.T
        plot_adjacency_matrix(adj_mat, ax, model, xlabel = 'genes', ylabel = 'genes')
    except:
        continue


# In[55]:


def compute_graph(adjacency_matrix):
    # create a directed graph from the adjacency matrix
    G = nx.from_numpy_array(adjacency_matrix, create_using=nx.DiGraph)
    return G

def compute_true_positives(adj_mat, significant_pairs):
    # compute the true positive edges, i.e. edges in the adjacency matrix that are also significant
    true_positives = np.logical_and(adj_mat, significant_pairs).astype(int)
    np.fill_diagonal(true_positives, 0)
    return true_positives

def compute_false_positives(adj_mat, significant_pairs):
    # compute the false positive edges, i.e. edges in the adjacency matrix that are not significant
    false_positives = np.logical_and(adj_mat, np.logical_not(significant_pairs)).astype(int)
    np.fill_diagonal(false_positives, 0)
    return false_positives

def compute_false_negatives(adj_mat, significant_pairs):
    # compute the false negative edges, i.e. edges that are significant but have no path in the adjacency matrix
    false_negatives = np.logical_and(np.logical_not(adj_mat), significant_pairs).astype(int)
    np.fill_diagonal(false_negatives, 0)
    return false_negatives

def compute_true_negatives(adj_mat, significant_pairs):
    # compute the true negative edges, i.e. edges that are not significant and have no path in the adjacency matrix
    true_negatives = np.logical_and(np.logical_not(adj_mat), np.logical_not(significant_pairs)).astype(int)
    np.fill_diagonal(true_negatives, 0)
    return true_negatives


# In[56]:


def f_beta_score(precision, recall, beta):
    return (1 + beta**2) * precision * recall / (beta**2 * precision + recall)

def get_scores(adj_mat):
    adj_mat_original = adj_mat
    n_indirect_list = list(range(1,11))
    evaluation_metrics = pd.DataFrame()

    adj_mat_list = [adj_mat_original]
    for n_indirect in n_indirect_list:
        adj_mat_completed_n = complete_with_indirect_edges(adj_mat_original, n_iterations=n_indirect)
        adj_mat_list.append(adj_mat_completed_n)
    adj_mat_completed = nx.to_numpy_array(nx.transitive_closure(nx.from_numpy_array(adj_mat_original, create_using=nx.DiGraph)))
    adj_mat_list.append(adj_mat_completed)
    n_indirect_list = [0] + n_indirect_list + ['inf']
    for adj_mat,n_indirect in zip(adj_mat_list, n_indirect_list):
        # compute the TP, FP, FN, TN
        true_positives = compute_true_positives(adj_mat, significant_pairs)
        false_positives = compute_false_positives(adj_mat, significant_pairs)
        false_negatives = compute_false_negatives(adj_mat, significant_pairs)
        true_negatives = compute_true_negatives(adj_mat, significant_pairs)
        
        assert np.sum(true_positives) + np.sum(false_positives) + np.sum(false_negatives) + np.sum(true_negatives) == adj_mat.shape[0] * (adj_mat.shape[1]-1), 'sum of all entries does not equal the possible number of edges'
        negatives = np.logical_not(significant_pairs)
        n_edges = np.sum(adj_mat)
        
        # compute the derived metrics
        TP_rate = np.sum(true_positives) / (np.sum(true_positives) + np.sum(false_negatives))
        FP_rate = np.sum(false_positives) / (np.sum(negatives))
        precision = np.sum(true_positives) / (np.sum(true_positives) + np.sum(false_positives))
        recall = np.sum(true_positives) / (np.sum(true_positives) + np.sum(false_negatives))
        f1_score = 2 * precision * recall / (precision + recall)
        f1_score = f_beta_score(precision, recall, 1)
        f05_score = f_beta_score(precision, recall, 0.5)
        accuracy = (np.sum(true_positives) + np.sum(true_negatives)) / (np.sum(true_positives) + np.sum(true_negatives) + np.sum(false_positives) + np.sum(false_negatives))
        shd = scpi.eval.structural_hamming_distance(significant_pairs, adj_mat)
        
        # add new row to the dataframe
        evaluation_metrics = pd.concat([evaluation_metrics, pd.DataFrame({'n_indirect': n_indirect, 'n_edges': n_edges, 'TP': np.sum(true_positives), 'FP': np.sum(false_positives),
                                    'FN': np.sum(false_negatives), 'TN': np.sum(true_negatives),
                                    'TP_rate': TP_rate, 'FP_rate': FP_rate,
                                    'precision': precision, 'recall': recall, 'f1_score': f1_score,
                                    'f05_score': f05_score, 'accuracy': accuracy, 'shd': shd}, index=[0])], ignore_index=True)
    evaluation_metrics = evaluation_metrics.set_index('n_indirect')
    return evaluation_metrics


# In[57]:


model_names = [
    'GRNBoost2',
    'GIES',
    'DCDI-G',
    'DCDI-Drop',
    #'DCDI-Drop-sigmoid-fixed',
    #'DCDI-NB',
    'DCDI-NB-sc',
    'Bicycle',
    'AVICI_GRN',
    "MeanDifference",
]
model_labels = [
    'GRNBoost2',
    'GIES',
    'DCDI-G',
    'DCDI-Drop',
    #'DCDI-sigmoid-fixed',
    #'DCDI-NB',
    'DCDI-NB-sc',
    'Bicycle',
    'AVICI_GRN',
    "MeanDifference",
]
Method_labels_all = model_labels+ ['CollecTRI']

# Scores over different completion ratios
verbose = False
n_models = len(model_names)
n_inidrect_vals = [0,1,2,'inf']
colors_hue = ['tab:blue','tab:cyan','tab:orange','tab:red','tab:purple']
colors_hue = sns.color_palette("ch:s=.25,rot=-.25", n_colors = len(n_inidrect_vals))

for score in ['n_edges','TP','FP','precision','recall','f05_score','shd']:
    fig, ax = plt.subplots()
    for j,n_inidrect in enumerate(n_inidrect_vals):
        values_all = []
        for i,model in enumerate(model_names):
            adj_mats = adj_mat_dict[model][-1]
            #if transpose[model]: adj_mats = [mat.T for mat in adj_mats]
            values_model = [get_scores(mat.T).loc[n_inidrect][score] for mat in adj_mats]
            if verbose: print(model,': \t',values_model)
            values_all.append(values_model)
        
        # nice-looking boxplot:
        sns.set_style("ticks")  # "white","dark","darkgrid","ticks"
        boxprops = dict(linestyle='-', linewidth=0.01, color=colors_hue[j],facecolor=colors_hue[j])
        flierprops = dict(marker='o', markersize=1,
                          linestyle='none')
        whiskerprops = dict(color='black')
        capprops = dict(color='black')
        medianprops = dict(linewidth=0, linestyle=None, color=colors_hue[j])
        offset = (-0.3 + j*0.6/3)
        
        ax.boxplot(values_all, notch=False, boxprops=boxprops, whiskerprops=whiskerprops,capprops=capprops, 
                   flierprops=flierprops, medianprops=medianprops,showmeans=False,patch_artist=True,
                   positions = np.arange(n_models)+offset+1,widths=0.2)
    
    #plt.vlines(np.arange(len(values_all))+0.5,0.1,1.0, color='grey',linestyle='dotted')
    ax.set_xticks(np.arange(len(model_labels))+1)
    ax.set_xticklabels(model_labels)
    plt.xticks(rotation=45)
    plt.vlines(np.arange(len(model_names))+0.5,0,1, color='lightgrey',
               linestyle='-',alpha=0.5,transform=ax.get_xaxis_transform())
    
    
    ax.set_ylabel(score, fontsize = 13)
    ax.set_title(score+' over different number of indirect edges added')
    legend_elements = [Patch(facecolor=colors_hue[i],
                         label=val) for i,val in enumerate(n_inidrect_vals)]
    plt.xlim(0.5,len(model_names)+0.5)

   
    ax.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1, 0.5))
    plt.tight_layout()
    filename = plot_folder + 'DE_edges_boxplot_'+score+'_v7.3'
    plt.savefig(filename+'.pdf')
    plt.savefig(filename+'.png',dpi=500)
    plt.show()


# In[36]:


# Scores over sample count
score = 'f05_score'
for n_inidrect in [0,'inf']:
    for model in model_names[:-1]:#+ ['CollecTRI']:
        print('model: ',model)
        adj_mats = adj_mat_dict[model]
        
        #print(get_scores(adj_mats[-1][0]))
        values = [[get_scores(mat.T).loc[n_inidrect][score] for mat in array] for array in adj_mats]
        #print(values)    
        
        x_vals = [0.125,0.25,0.5,0.7,0.9,1.0]
        samples = np.round(n_obs*np.array(x_vals))
        
        means = np.nanmean(values,axis=1)
        error = np.nanstd(values,axis=1)/np.sqrt(5)
        
        #means2 = np.mean(overlap_array2,axis=1)
        #error2 = np.std(overlap_array2,axis=1)/np.sqrt(25)
        print(means)
        print(error)
        print(len(samples),len(means),len(error))
        plt.errorbar(samples,means,yerr=error,label=model,marker='.', capsize=2)
    
    plt.title(score+' over sample size')
    #plt.title('$F_{0.5}$-score of graph (with indirect edges) over sample size')
    lgd = plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.ylabel(score)
    plt.xlabel('number of samples utilized (obs. + interv.)')
    plt.show()



# In[54]:


model_names = [
    'GRNBoost2',
    'GIES',
    'DCDI-G',
    'DCDI-Drop',
    #'DCDI-Drop-sigmoid-fixed',
    #'DCDI-NB',
    'DCDI-NB-sc',
    'AVICI_GRN',
    'Bicycle',
    "MeanDifference",
]
model_labels = [
    'GRNBoost2',
    'GIES',
    'DCDI-G',
    'DCDI-Drop',
    #'DCDI-sigmoid-fixed',
    #'DCDI-NB',
    'DCDI-NB-sc',
    'AVICI_GRN',
    'Bicycle',
    "MeanDifference",
]

# Errorbar plot - precision v recall
print(colors)
fig,ax = plt.subplots(1, 1)
n_inidrect = 'inf'
for i,model in enumerate( model_names+ ['CollecTRI']):
    print(i,model)
    adj_mats = adj_mat_dict[model]
    prec_vals = [get_scores(mat.T).loc[n_inidrect]['precision'] for mat in adj_mats[-2]]
    rec_vals = [get_scores(mat.T).loc[n_inidrect]['recall'] for mat in adj_mats[-2]]

    mean_prec = np.mean(prec_vals)
    std_prec = np.std(prec_vals)/np.sqrt(len(prec_vals))
    mean_rec = np.mean(rec_vals)
    std_rec = np.std(rec_vals)/np.sqrt(len(rec_vals))
    print(prec_vals,rec_vals)
    ax.errorbar(mean_rec,mean_prec,xerr=std_rec,yerr=std_prec,label = model,marker=markers[i],capsize=2,color=colors[i])
lgd = ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
plt.grid()

ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.set_title('Precision and Recall of inferred Edges to DE Gene pairs')
plt.savefig('./plots/exp/shuffled/Frangieh_'+str(n_genes)+'_DE_Mat_recall-prec_v1.png', bbox_inches='tight')
plt.savefig('./plots/exp/shuffled/Frangieh_'+str(n_genes)+'_DE_Mat_recall-prec_v1.pdf', bbox_inches='tight')
plt.show()


# ### GRN plots:


# GRN plots:
matrices = []
for method in ['AVICI_GRN','GRNBoost2','GIES','DCDI-Drop','Bicycle']:
    matrices.append(adj_mat_dict[method][-1][0])
matrices.append(collectri_mat)

for method,mat in zip(['AVICI_GRN','GRNBoost2','GIES','DCDI-Drop','Bicycle','CollecTRI'],matrices):
    df = pd.DataFrame(mat,index=adata.var_names,columns = adata.var_names)
    cl = sns.clustermap(df,xticklabels=True,yticklabels=True,cmap='grey')
    cl.fig.suptitle ('GRN of '+method, fontsize=20)
    plt.tight_layout()
    plt.savefig('./plots/exp/Frangieh_'+str(n_genes)+'_adjacency_'+method+'.png')
    plt.savefig('./plots/exp/Frangieh_'+str(n_genes)+'_adjacency_'+method+'.pdf')
    plt.show()
for method,mat in zip(['AVICI_GRN','GRNBoost2','GIES','DCDI-Drop','Bicycle','CollecTRI'],matrices):
    plt.matshow(mat,cmap='grey')
    plt.title('GRN of '+method, fontsize=20)
    plt.tight_layout()
    plt.savefig('./plots/exp/Frangieh_'+str(n_genes)+'_adjacency_mat_'+method+'.png')
    plt.savefig('./plots/exp/Frangieh_'+str(n_genes)+'_adjacency_mat_'+method+'.pdf')
    plt.show()


