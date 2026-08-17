import os, sys
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as mtick
from anndata import AnnData
from scipy.optimize import curve_fit

sys.path.append('../scp_infer/src')
import scp_infer as scpi
from scp_infer.inference.dcdi import DCDIImp

def plot_errorbar(x_vals,value_dict,model_names, colors = None, filename = None, xlabel = None, ylabel = None, title = None, x_log = False, y_log= False, show = True,ylim=None, fill=False, x_invert=False, SE = True,legend_outside=False,save_pdf=True):
    # False omission ratio
    fig,ax = plt.subplots(dpi=200)
    mean_vals = {}
    std_vals = {}
    if fill:
        linestyle = ':'
    else:
        linestyle = 'solid'
    for model in model_names:
        mean_vals[model]= [np.nanmean(i) for i in value_dict[model]]
        std_vals[model] = [np.nanstd(i) for i in value_dict[model]]
        if SE:
            std_vals[model] = [np.nanstd(i) for i in value_dict[model]]/np.sqrt(len(value_dict[model][0]))
    
    for i, model_name in enumerate(model_names):
        col = colors[i] if colors is not None else None
        ax.errorbar(x_vals,mean_vals[model_name], yerr = std_vals[model_name], linestyle=linestyle, marker='.', capsize=2, color = col,label=model_name)
        if fill:
            ax.fill_between(x_vals, mean_vals[model_name]-std_vals[model_name], mean_vals[model_name]+std_vals[model_name], alpha=0.15,color = col)

    if x_log:
        ax.set_xscale('log')
        ax.xaxis.set_major_formatter(mtick.ScalarFormatter())
        ax.set_xticks( x_vals )
    if y_log:
        ax.set_yscale('log')
    if ylim is not None:
        ax.set_ylim(ylim)
    if x_invert:
        plt.gca().invert_xaxis()
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid('dotted')
    if legend_outside:
        lgd = ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    else:
        plt.legend()
    if filename is not None:
        plt.savefig(filename, bbox_inches='tight')
        if save_pdf:
            plt.savefig(filename[:-4]+'.pdf', bbox_inches='tight')
    if show:
        plt.show()
    return fig,ax

def plot_scatter_error(xvals,yvals,model_names,filename = None, xlabel = None, ylabel = None, 
                       title = None, show = True,save_pdf=True, markers=None, colors=None,figsize=(8,4)):
    fig,ax = plt.subplots(dpi=200, figsize=figsize)
    for i,model in enumerate(model_names):
        x_vals = xvals[i]
        y_vals = yvals[i]
    
        mean_x = np.mean(x_vals)
        std_x = np.std(x_vals)
        mean_y = np.mean(y_vals)
        std_y = np.std(y_vals)
        ax.errorbar(mean_x,mean_y,xerr=std_x,yerr=std_y,label = model,marker=markers[i],color=colors[i],capsize=2)
    lgd = ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.grid()
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    plt.tight_layout()
    if filename is not None:
        plt.savefig(filename, bbox_inches='tight')
        if save_pdf:
            plt.savefig(filename[:-4]+'.pdf', bbox_inches='tight')
    plt.show()

def plot_violin(adata_obj, title = None, filename = None):
    sns.set(style="whitegrid")
    sns.set(rc={'figure.figsize': (20, 10)})
    perturbed_genes = adata_obj.var_names[adata_obj.var['gene_perturbed']]
    n_genes = adata_obj.n_vars
    df = pd.DataFrame(columns=['Expression', 'Perturbed', 'Gene'])

    # transform sparse array to dense array
    if not isinstance(adata_obj.X, np.ndarray):
        counts = adata_obj.X.toarray()
    else:
        counts = adata_obj.X

    for gene in perturbed_genes[:n_genes]:
        perturbed_gene_mask = adata_obj.obs['perturbation'] == gene
        non_perturbed_gene_mask = adata_obj.obs['non-targeting']
        #perturbed_gene_expression = counts[perturbed_gene_mask, adata_obj.var_names.get_loc(
        #    gene)]
        non_perturbed_gene_expression = counts[non_perturbed_gene_mask, adata_obj.var_names.get_loc(
            gene)]
        #for expr_val in perturbed_gene_expression:
        #    df.loc[len(df)] = [expr_val, True, gene]
        for expr_val in non_perturbed_gene_expression:
            df.loc[len(df)] = [expr_val, False, gene]

    # sns.violinplot(data=df, x='Perturbed', y='Expression')
    sns.violinplot(data=df, x="Gene", y="Expression", cut=0, bw_adjust=.5, inner="quart", density_norm='width')
    plt.xlabel(None)
    plt.ylabel("Expression", fontsize=15)
    plt.title(title, fontsize=20)
    plt.xticks(rotation=0, fontsize=15)
    if filename is not None:
        plt.savefig('./plots/'+filename)
    plt.show()

def plot_dag(graph: nx.Graph, filename = None):
    """Plot a directed acyclic graph with topological ordering using networkx.

    Args:
        graph: networkx graph


    Returns:
        None
    """
    G = graph
    for layer, nodes in enumerate(nx.topological_generations(G)):
        # `multipartite_layout` expects the layer as a node attribute, so add the
        # numeric layer value as a node attribute
        for node in nodes:
            G.nodes[node]["layer"] = layer

    pert_nodes = [node for node in G if G.pred[node] != {}]

    # Compute the multipartite_layout using the "layer" node attribute
    pos = nx.multipartite_layout(G, subset_key="layer", align='horizontal')
    for k in pos:
        pos[k][-1] *= -1

    fig, ax = plt.subplots(figsize=(5, 5))
    # 1. draw base Graph
    # color source nodes red
    color_map = []
    for node in G:
        if G.pred[node] == {}:
            color_map.append('green')
        else:
            color_map.append('blue')

    nx.draw_networkx(G, pos=pos, ax=ax, node_color=color_map)
    ax.set_title("Base Graph")

    fig.tight_layout()
    if filename is not None:
        plt.savefig('./plots/'+filename)
    plt.show()

def adata_split_holdout(adata_obj_val, adata_obj_train):
    """split adata validation between held out samples and completely held out interventions"""
    train_perts = adata_obj_train.obs['perturbation'].unique().tolist()
    sample_holdout_mask = adata_obj_val.obs['perturbation'].isin(train_perts)
    sample_holdout = adata_obj_val[sample_holdout_mask]
    interv_holdout = adata_obj_val[~sample_holdout_mask]
    
    return sample_holdout,interv_holdout

def recall(gt_adjacency: np.ndarray, pred_adjacency: np.ndarray, indirect: bool = False, symmetric: bool = False) -> float:
    """Calculate the recall of the predicted adjacency matrix.

    Args:
        gt_adjacency: The ground-truth adjacency matrix.
        pred_adjacency: The predicted adjacency matrix.
        indi

    Returns:
        float: The recall of the predicted adjacency matrix.
    """
    tp = np.sum(np.logical_and(gt_adjacency, pred_adjacency))
    fn = np.sum(np.logical_and(gt_adjacency, np.logical_not(pred_adjacency)))
    return tp / (tp + fn)

def f_score(precision,recall,beta):
    """calculate F-beta score for given precision,recall"""
    if precision == 0 or recall == 0:
        return 0.0  # F1-score is zero if either precision or recall is zero

    return (1+beta**2) * (precision*recall)/((beta**2 * precision) + recall)
    

def random_adj(pred_adj):
    """Create random graph/adjacency matrix with same number of edges as given one.

    Should not have self-loops, i.e. diagonal should be zero.
    """
    #assert np.min(pred_adj) >= 0 and np.max(pred_adj) <= 1
    n_edges = np.sum(pred_adj)
    n = pred_adj.shape[0]
    adj = np.zeros((n, n))
    viable_edges = [(i, j) for i in range(n) for j in range(n) if i != j]
    np.random.shuffle(viable_edges)
    for i, j in viable_edges[:int(n_edges)]:
        adj[i, j] = 1
    return adj

#def shuffle_plot(x_vals,value_dict,model_names,colors = None, filename = None, xlabel = None, ylabel = None, title = None, x_log = False, show = True):
#    for model in model_names:
#        for i, xval in x_vals:
#            adjacencies = 
#            for j,d


def choose_best_loss(model_name: str, location_folder: str,model_folder_names: str,adata_obj: AnnData):
    """
    Select a DCDI Model from a selection of different hyperparameters by which has the best (lowest) loss on a validation set.

    1. Load each model from saved weights with pkl
    2. evaluate NLL on given validation set
    3. return results to pick winner

    Arguments:
        location_folder: location where all model checkpoints are stored
        folder_names: subfolders for each model to compare
        adata_obj: validation dataset

    Returns:
        loss_values: NLL loss values of each model on the validation data
        opt_index: index of best performing model
    """
    loss_values = []
    scpi.adata.convert_perturb_labels_to_onehot(adata_obj)
    #perturbed_gene_indices = scpi.adata.convert_onehot_to_indices(adata_obj)
    if model_name == 'DCDI-NB':
            adata_obj = adata_obj.copy()
            adata_obj.X = (np.exp(adata_obj.X)-1).astype(int)
    for model_folder in model_folder_names:
        # 1. Load Dataset File
        
        #dataset = split_datasets[j]
        #dataset_val = split_datasets_val[j]
        #for d in dataset, dataset_val: scpi.adata.convert_perturb_labels_to_onehot(d)
        
        
        # 2. Load trained DCDI Model
        dcdi_output_dir = os.path.join(location_folder,model_folder)
        #print(adata_obj)
        #print(dcdi_output_dir)
                
        imp_instance = DCDIImp(
            adata_obj, 
            output_dir = dcdi_output_dir, 
            model = model_name,
            train_samples = 0.9,
            verbose=True,
        )
        #imp_instance.opt.train_samples = 0.8    # set train samples to zero to use all of the supplied val set for computing loss
        imp_instance.convert_data()
        loss = imp_instance.compute_loss(adata_obj)       # Loss before loading model (random)
        
        imp_instance.load_model('train/model.pkl')
        
        # 3. Identify Validation and holdout genes and evaluate DCDI NLL Loss on them      
        loss_val   = imp_instance.compute_loss(adata_obj) # Loss after loading model
        #print('model_folder: ',model_folder)
        #print('validation loss; ',loss_val)
        loss_values.append(loss_val.item())
    return loss_values

def sigmoid_simple(x):
  return 1 / (1 + np.exp(-x))

def sigmoid(x,k,b):
    return 1/(1+ np.exp(-k * (x-b)))


def sigmoid_function(x, x_0, k):
    return 1 - 1 / (1 + np.exp(-k * (x - x_0)))


def fit_sigmoid(adata_obj):
    """fit a sigmoid to mean-sparsity of given count matrix and return parameter
    
    p_drop = 1- 1/(1+exp(-k(x-b)))

    """
    # 1. get means and sparsity
    dataset_nt = adata_obj[adata_obj.obs['perturbation']=='non-targeting']
    nnz_counts = np.sum(dataset_nt.X==0,axis=0)/dataset_nt.X.shape[0]

    mean_expr_per_gene_nnz = []
    for vals in dataset_nt.X.T:
        nnz_mean=vals[vals!=0].mean()
        mean_expr_per_gene_nnz.append(nnz_mean)
    # 2. Define the logistic function
    
    # 3. Function to optimize the logistic function parameters
    def fit_sigmoid_function(x_data, y_data, plot = False):
        # Initial guesses for L, x_0, and k
        initial_guess = [np.median(x_data), 1]
        
        # Use curve_fit to find the optimal parameters
        popt, pcov = curve_fit(sigmoid_function, x_data, y_data, p0=initial_guess)
        
        return popt
    
    # 4. fit sigmoid to data
    optimal_params = fit_sigmoid_function(mean_expr_per_gene_nnz, nnz_counts)
    # Extract the parameters
    x0_opt, k_opt = optimal_params
    print(f"Optimized parameters:\n x_0 = {x0_opt}\nk = {k_opt}")
    
    # 5. Plot the original data and the fitted logistic curve
    if plot:
        x_data = np.linspace(0, 3, 100)
        plt.scatter(mean_expr_per_gene_nnz, nnz_counts, label='Data', color='red')
        plt.plot(x_data, sigmoid_function(x_data, *optimal_params), label='Fitted Logistic Function', color='blue')
        plt.title('Logistic Function Fit')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.legend()
        plt.show()

    return x0_opt, k_opt


def split_seen_unseen(dataset):
    """creates labels in .obs['holdout_set'] that annotate train and val set and split the validation into seen and unseen perturbations
    non-targeting -> 
    
    """
    seen_perturbations = dataset[dataset.obs['set']=='train'].obs['perturbation'].unique()
    seen_pert_samples = dataset.obs['perturbation'].isin(seen_perturbations)
    #print(seen_perturbations)
    dataset.obs['holdout_set'] = [	
        'train' if s=='train' 
        else 
        'seen' if p in seen_perturbations 
        else 
        'unseen'
        for s,p in zip(dataset.obs['set'],dataset.obs['perturbation'])
    ]
    dataset.obs['holdout_seen'] = [	
        s=='val'  and ((p in seen_perturbations) or p=='non-targeting')
        for s,p in zip(dataset.obs['set'],dataset.obs['perturbation'])
    ]    
    dataset.obs['holdout_unseen'] = [	
         s=='val'  and ((p not in seen_perturbations) or p=='non-targeting')
        for s,p in zip(dataset.obs['set'],dataset.obs['perturbation'])
    ]
    #print(dataset.obs['holdout_set'].value_counts())
    assert  (dataset.obs['holdout_set']=='seen').sum() + (dataset.obs['holdout_set']=='unseen').sum() == (dataset.obs['set']=='val').sum()
 



def matrix_undo_log(X, denormalize=True, return_factor = False,verbose=False):
    """
    Apply expm1 transformation to the input matrix and optionally undo row-wise normalization.
    
    Parameters:
        X (np.ndarray): Input matrix.
        denormalize (bool): If True, undo row-wise normalization.
    
    Returns:
        np.ndarray: Processed matrix.
    """
    # Apply the expm1 transformation
    Z = np.expm1(X)
    
    if denormalize:
        # Compute the minimum non-zero value for each row efficiently
        min_vals = np.min(np.where(Z > 0, Z, np.inf), axis=1)
        
        # Perform the row-wise normalization using the inverse of min_vals
        rescale_factor = np.array(1 / min_vals)
        Z = Z * rescale_factor[:, np.newaxis]

        # multiply rows where 1 was missing by 2
        #nz_rows = np.where([np.sum(np.abs(row - np.rint(row))) >= 0.01 for row in Z])[0]
        nz_rows = np.where(np.any(np.abs(Z - np.rint(Z)) >= 0.01, axis=1))
        if verbose:
            print(nz_rows)
            print(np.shape(nz_rows))
        rescale_factor[nz_rows] = rescale_factor[nz_rows] * 2
        Z[nz_rows] = Z[nz_rows]*2

    # Check if all elements are close enough to integers
    if np.any(np.abs(Z - np.rint(Z)) >= 0.01):
        raise ValueError('Some elements are not close enough to integers.')

    # Round to the nearest integer
    Z = np.rint(Z)
    
    if return_factor:
        return Z, rescale_factor
    else:
        return Z





def rescale_adata(adata, dataframe_file="../data/edited/"+'Perturb-CITE-Seq-Co-culture-40-genes-resize_factors.csv'):
    resize_factors = pd.read_csv(dataframe_file,index_col=0)
    adata.obs = adata.obs.join(resize_factors, how='left')
    count_mat,_ = matrix_undo_log(adata.X, denormalize=True,return_factor = True)
    adata.X = np.log1p([row / s_f for row,s_f in zip(count_mat,adata.obs['resize_factor_b'])])


def binarize_at_thresholds(W: np.ndarray) -> list[tuple[float, np.ndarray]]:
    """
    Binarize a weighted matrix at every unique threshold where the binary
    matrix changes (i.e. at each unique non-zero absolute weight value).
    """
    abs_W = np.abs(W)

    # Unique thresholds: every distinct non-zero weight value
    thresholds = np.unique(abs_W[abs_W > 0])

    results = []
    for t in thresholds:
        B = (abs_W >= t).astype(np.uint8)
        results.append((t, B))

    return results

def weighted_f_score(gt_mat, w_adj, beta):
    """calculate max F-beta score for given weighted adj-matrix and GT-matrix"""
    binary_matrices = binarize_at_thresholds(w_adj)
    precisions = [scpi.eval.precision(gt_mat, adj) for (t,adj) in binary_matrices]
    recalls =    [scpi.eval.recall(gt_mat, adj)    for (t,adj) in binary_matrices]

    f_scores = [f_score(precision,recall,beta) for precision,recall in zip(precisions,recalls)]
    return np.max(f_scores)

