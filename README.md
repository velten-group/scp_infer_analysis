# `scp_infer` Analysis

This repostory contains the code to reproduce the findings in the benchmark paper of interventional causal structure learning methods for gene regulatory networks.

The source code as well as installation instruction can be found in the scpi_infer repository.

This repository is structured in the following manner:



## 1. Synthetic
The code to reproduce the findings with synthetic data.
`simulated_data_eval-simple.ipynb` performs the analysis on the technical-nosie-free datasets, `technical_noise_eval_run17.ipynb` performs the analysis with technical noise.

#### synthetic/data-gen
The code to generate synthetic gene expression datasets from the given input parameters. Here `sergio-knockdown-run.ipynb` was used to create the datasets, the other notebooks can be used to experiment with simulation parameters and view the resulting datasets in more detail.

#### Syntetheic/inference
Utilities for applying specifically Mean-Difference and AVICI.


## 2. Experimental
The code to reproduce the findings with experimental data.

`data_preprocessing_PerturbCITE.ipynb` was used for data-preprocessing of the Perturb-CITE-Seq dataset by [Frangieh et al](https://www.nature.com/articles/s41588-021-00779-1).

experimental/inference contains the individual scripts that were used for applying the methods on the experimental dataset.

`experimental_data_eval_plots_subsamp2.py` contains the code for the downstream analysis of the method outputs.

The `etc` folder contains two additional notebooks, which examine the behaviour of the Wasserstein-Distance metric, and the DCDI-NB model, but which weren't directly used in the publication.
