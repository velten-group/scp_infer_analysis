import numpy as np
import random
import networkx as nx
import pandas as pd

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


