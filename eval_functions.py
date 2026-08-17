import numpy as np
import random
import networkx as nx
import pandas as pd
import scanpy as sc
import scipy.stats as stats
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

def create_random_adjacency_matrix(size, num_edges):
    """
    Create a random adjacency matrix with a specific number of edges.
    
    Args:
        size (int): Number of nodes in the graph (size of the matrix).
        num_edges (int): Number of edges to include in the graph.
    
    Returns:
        numpy.ndarray: Random adjacency matrix.
    """
    if num_edges > size * (size - 1):
        raise ValueError("Too many edges for the number of nodes.")
    
    # Initialize a size x size adjacency matrix with zeros
    adj_matrix = np.zeros((size, size), dtype=int)
    
    # Get all possible pairs of node indices for edges (excluding self-loops)
    possible_edges = [(i, j) for i in range(size) for j in range(size) if i != j]
    
    # Randomly sample edges
    selected_edges = random.sample(possible_edges, num_edges)
    
    # Add edges to the adjacency matrix
    for i, j in selected_edges:
        adj_matrix[i, j] = 1  # For directed graph
    
    return adj_matrix

def threshold_to_n_edges(adj_matrix: np.ndarray, target_edges: int) -> np.ndarray:
    """
    Threshold a weighted directed adjacency matrix to get exactly target_edges edges.

    Parameters
    ----------
    adj_matrix   : 2D numpy array of weighted edges (can be positive or negative)
    target_edges : desired number of edges in the output

    Returns
    -------
    binary adjacency matrix (0/1) with exactly target_edges edges
    """
    adj = np.array(adj_matrix, dtype=float)
    np.fill_diagonal(adj, 0)
    abs_adj = np.abs(adj)

    weights = abs_adj.flatten()
    max_possible = (weights > 0).sum()

    if target_edges > max_possible:
        raise ValueError(f"target_edges ({target_edges}) exceeds number of non-zero edges ({max_possible})")
    if target_edges < 0:
        raise ValueError("target_edges must be non-negative")

    sorted_weights = np.sort(weights)[::-1]
    threshold = sorted_weights[target_edges - 1] if target_edges > 0 else np.inf

    binary = (abs_adj >= threshold).astype(int)
    np.fill_diagonal(binary, 0)

    # Handle ties: if we have too many edges, remove extras at the threshold value
    actual_edges = binary.sum()
    if actual_edges > target_edges:
        tie_positions = np.argwhere((abs_adj == threshold) & (binary == 1))
        n_to_remove = int(actual_edges - target_edges)
        for idx in tie_positions[:n_to_remove]:
            binary[idx[0], idx[1]] = 0

    return binary

def read_gmt(file):
    gene_sets = {}
    with open(file) as f:
        for line in f:
            line = line.strip().split("\t")
            gene_sets[line[0]] = line[2:]
    return gene_sets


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
    return n_matches/n_pairs if n_pairs > 0 else 0

def hallmark_overlap(grn,gene_names,filename = 'etc/h.all.v2024.1.Hs.symbols.gmt'):
    gene_sets = read_gmt(filename)
    return gene_set_overlap(grn, gene_names, gene_sets)

def jaccard_index(mat1,mat2):
    intersection = np.sum(np.logical_and(mat1,mat2))
    union = np.sum(np.logical_or(mat1,mat2))
    return intersection/union

def overlap_index(mat1,mat2):
    """what should i normaliyze here?"""
    jaccard = jaccard_index(mat1,mat2)
    print(jaccard)


def overlap_consistency(mat_array):
    """calculate the consistency of adjacency matrix when subsampling
    mat_array: list of lists of adjacency matrices (overlap calculated with respect to last matrices)
        e.g. 5 x (3 matrices)
        score is calculated for each pairings m40xm50, m40xm51, ..., m42xm52
    """
    length = len(mat_array)
    n_samp =len(mat_array[0])
    jaccard_array = []

    for i_sample in range(length):
        jaccard_list = []
        for i in range(n_samp):
            for j in range(n_samp):
                jaccard_list.append(jaccard_index(
                    mat_array[i_sample][i],
                    mat_array[-1][j]
                ))
        jaccard_array.append(jaccard_list)
    return jaccard_array    

def get_DE_expression_matrix(adata, score = 'z-score', ):
    """ 
    Returns a matrix with the DE scores for each gene under each perturbation.
    """
    genes = adata.var_names
    perturbed_genes = adata.var_names[adata.var['gene_perturbed']]
    DE_measures = pd.DataFrame(columns=['perturbation','gene','wasserstein','z-score','pval','logfoldchanges'], dtype=float)

    adata.obs['perturbation_group'] = adata.obs['perturbation']
    adata.obs['perturbation_group'] = adata.obs['perturbation_group'].astype('category')
    key = 'rank_genes_perturbations'
    sc.tl.rank_genes_groups(adata, groupby='perturbation_group', method='t-test', key_added=key, reference='non-targeting')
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


# Weighted Plot Functions

from sklearn.metrics import precision_recall_curve, auc, average_precision_score
from sklearn.metrics import PrecisionRecallDisplay

def get_flat(M):
    n = M.shape[0]
    mask = ~np.eye(n, dtype=bool)  # exclude diagonal
    flat_vals = M[mask].ravel()
    return flat_vals

def compute_auprc(W, A):
    n = W.shape[0]
    mask = ~np.eye(n, dtype=bool).T  # exclude diagonal (not upper tri)

    scores = W[mask].ravel()
    labels = A[mask].ravel().astype(int)

    precision, recall, thresholds = precision_recall_curve(labels, scores)
    #print("prec: ")
    #print(precision)
    #print("recall: ")
    #print(recall)
    #auprc = auc(recall, precision)
    auprc = average_precision_score(labels, scores)

    return precision, recall, thresholds, auprc

def compute_prec_rec_curve(values_dict, gt_matrices, model_names_curve, test_split):
    # 1. PR-Curves
    for i,model in enumerate(model_names_curve):
        print(model)
        #values = np.array(value_dict[model][i])
        w_adj_matrices = weighted_adj_mat_dict[model][test_split]
        #print('precisons: ',np.mean(precision_vals[model][j]))
        #print('recalls: ',np.mean(recall_vals[model][j]))
        #print('mean_w: ',np.mean(w_adj_matrices))
        #print('gt_sum: ',np.sum(gt_matrices))
        auprcs = []
        scores_arr = []
        labels_arr = []
        for w_mat, gt_mat in zip(w_adj_matrices, gt_matrices):
            scores = get_flat(np.abs(w_mat))
            labels = get_flat(gt_mat).astype(int)
            scores_arr.append(scores)
            labels_arr.append(labels)
        _,_,_, auprc = compute_auprc(w_mat,gt_mat)
        precision, recall, thresholds = precision_recall_curve(np.array(labels_arr).flatten(),np.array(scores_arr).flatten())
        auprcs.append(auprc)
        #plot_adjacency_matrix(boots_adj, ax, model+ ' - Bootstrap adjacency', xlabel = 'genes', ylabel = 'perturbations', filename = filename)
        #pr_display = PrecisionRecallDisplay.from_predictions(labels,scores, ax=ax, alpha=0.8, color =  colors[i])
        #plt.plot(recall, precision, color =  colors[i], alpha=1.0, label = f"{model} - AUPRC: {np.mean(auprcs):.2f}")
        print("AUPRC: ",np.mean(auprcs))
        #plt.plot ([-1,-1.1], [0,0], label = f"{model} - AUPRC: {np.mean(auprcs):.2f}", color =  colors[i])
        values_dict[model] = (recall, precision, np.mean(auprcs))

def compute_prec_rec_points(values_dict, gt_matrices, model_names_points, test_split):
    for i,model in enumerate(model_names_points):
        print(model)
        matrices = adj_mat_dict[model][-2]
        w_matrices = weighted_adj_mat_dict[model][-2]
        precisons = [
            scpi.eval.precision(gt_mat, adj) for gt_mat,adj in zip(gt_matrices,matrices)
        ]
        recalls = [
            scpi.eval.recall(gt_mat, adj) for gt_mat,adj in zip(gt_matrices,matrices)
        ]
        prec = np.mean(precisons)
        prec_se = np.std(precisons) / np.sqrt(len(precisons))
        rec = np.mean(recalls)
        rec_se = np.std(recalls) / np.sqrt(len(recalls))
        values_dict[model] = (rec, prec, rec_se, prec_se)


def plot_PRC(values_dict, model_names_curve, model_names_points, test_split,  version, title, colors, markers,filename,
             collectri_x = None, collectri_y = None,
             x_label = None, y_label = None, x_lim = None, y_lim = None, y_tick_fmt = None, legend = True, AUPRC = True, plot = True, plot_folder = None):
    """ Plot Precision - Recall mixed Curve x Points
    values_dict:
    if model in names_curve: curve_x, curve_y
    if model in names_points: point_x, point_y, xerr, yerr
    """
    fig, ax = plt.subplots()
    for i,model in enumerate(model_names_curve):
        print(model)
        curve_x, curve_y, auprc = values_dict[model]
        #print(curve_x,curve_y)
        if AUPRC:
            label = f"{model} - AUPRC: {auprc:.2f}"
        else:
            label = model
        plt.plot(curve_x, curve_y, color =  colors[i], alpha=1.0, label = label)
    # 2. inidivdual P-R Points
    for i,model in enumerate(model_names_points):
        point_x, point_y, xerr, yerr = values_dict[model]
        plt.errorbar(point_x,point_y, xerr = xerr, yerr = yerr, label = model, color = colors[i+len(model_names_curve)], marker = markers[i+len(model_names_curve)],capsize=2)

    if collectri_x is not None:
        ax.errorbar(collectri_x,collectri_y,marker='o',label='CollecTRI',color='tab:brown')
    # 3. Plot style and export
    if legend:
        plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    if x_lim is not None:
        plt.xlim(x_lim)
    if y_lim is not None:
        plt.ylim(y_lim)
    if x_label is not None:
        plt.xlabel(x_label, fontsize = 14)
    if y_label is not None:
        plt.ylabel(y_label, fontsize = 14)
    if y_tick_fmt is not None:
        ax.yaxis.set_major_formatter(FormatStrFormatter(y_tick_fmt))
    plt.title(title, fontsize = 15)
    #plt.axis('equal')
    #plt.tight_layout()
    if plot:
        plt.savefig(plot_folder +filename+"_"+version+ ".pdf", bbox_inches='tight')
        plt.show()
    else: 
        return fig,ax