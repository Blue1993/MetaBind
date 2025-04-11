import pandas as pd
import numpy as np
import multiprocessing
from joblib import Parallel, delayed
import os
from urllib import request
import random
import json, pickle
from collections import OrderedDict
import networkx as nx
from scipy.sparse import dok_matrix
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.cluster.hierarchy import fcluster
from graphein.protein.config import ProteinGraphConfig
from graphein.protein.graphs import construct_graph
import graphein.protein as gp
from graphein.protein import secondary_structure
import torch.nn.functional as F
from graphein.protein.edges.distance import (add_peptide_bonds,
                                             add_hydrogen_bond_interactions,
                                             add_disulfide_interactions,
                                             add_ionic_interactions,
                                             add_aromatic_interactions,
                                             add_aromatic_sulphur_interactions,
                                             add_hydrophobic_interactions,
                                             add_cation_pi_interactions,
                                             add_k_nn_edges
                                            )
from graphein.protein.features.nodes.amino_acid import amino_acid_one_hot, expasy_protein_scale,meiler_embedding
from functools import partial
from torch_geometric.data import Data, InMemoryDataset, DataLoader, Batch
from torch_geometric.utils import mask_to_index #, cumsum, scatter
import numpy as np
import pandas as pd

import os
import torch
from tqdm import tqdm
from torch_geometric.data import HeteroData
from scipy.spatial.distance import cdist

import multiprocessing
from joblib import Parallel, delayed

# (Tien et al. 2013) 
# Tien, Matthew Z., et al. 
# "Maximum allowed solvent accessibilites of residues in proteins." 
# PloS one 8.11 (2013): e80635.
max_asa_dict = {
    'ALA': 129, 'ARG': 274, 'ASN': 195, 'ASP': 193, 'CYS': 167,
    'GLN': 225, 'GLU': 223, 'GLY': 104, 'HIS': 224, 'ILE': 197,
    'LEU': 201, 'LYS': 236, 'MET': 224, 'PHE': 240, 'PRO': 159,
    'SER': 155, 'THR': 172, 'TRP': 285, 'TYR': 263, 'VAL': 174
}

def calculate_relasa(row):
    amino_acid = row.name.split(':')[1]
    asa = row['asa']
    if amino_acid in max_asa_dict:
        max_asa = max_asa_dict[amino_acid]
        relasa = min(asa / max_asa, 1.0)
        return relasa
    else:
        return None

def dssp_embedding(df,pdb_df):
    cols = df.columns
    pdb_df = pdb_df.set_index('node_id')
    df_merged = pd.merge(pdb_df, df, how ='left', on = ['node_id'])[cols]
    if 'asa' in cols:
        df_merged['asa'] = df_merged.apply(calculate_relasa, axis=1)
    if 'phi' in cols:
        df_merged['phi'] = df_merged.phi.apply(lambda x: 0. if x==360 else x/180)
    if 'psi' in cols:
        df_merged['psi'] = df_merged.psi.apply(lambda x: 0. if x==360 else x/180)
    return df_merged

def get_protein_graph(pid, protein_dir, config=None, force_reload=False):
    save_file_path = os.path.join(protein_dir,f'processed/{pid}.graphein')
    pdb_file_path = os.path.join(protein_dir,f'raw/{pid}.pdb')
    if os.path.isfile(save_file_path) and not force_reload:
        g = torch.load(save_file_path)
    else:
        os.makedirs(os.path.dirname(save_file_path), exist_ok=True)
        if config is None:
            dssp = gp.DSSPConfig(executable='/home/khh0813/anaconda3/envs/rein/bin/mkdssp')
            config = ProteinGraphConfig(dssp_config=dssp,
                                        edge_construction_functions=[add_peptide_bonds,
                                                                    add_hydrogen_bond_interactions,
                                                                    add_ionic_interactions,
                                                                    add_aromatic_sulphur_interactions,
                                                                    add_hydrophobic_interactions,
                                                                    add_cation_pi_interactions],
                                        node_metadata_functions = [amino_acid_one_hot, meiler_embedding,expasy_protein_scale]
                                        )
        g = construct_graph(config=config, path=pdb_file_path)
        g = secondary_structure(g)
        torch.save(g,save_file_path)
    return g

def get_prot_dict(g, start_idx=1, node_feature_names=None, node_dssp_names=None):
    n_residue = g.number_of_nodes()
    prot_dict = {'n_residue':n_residue}
    #* node feature
    Rind2nind = {}
    Rname2nind = {}
    node_features = []
    # ptr = 289 if PLIP_results['uniprot_id']=='Q9Y233' else -1
    for i, (n,d) in enumerate(g.nodes(data=True)):
        Rname2nind[n] = i
        Rind2nind[int(n.split(':')[2])-start_idx] = i
        aa = np.concatenate([d[ntype] for ntype in node_feature_names],-1)
        node_features.append(aa)
    x_t = np.stack(node_features)
    if node_dssp_names is not None:
        dssp_df =  g.graph["dssp_df"].loc[:,node_dssp_names]
        processed_dssp_df = dssp_embedding(dssp_df,g.graph['pdb_df'])
        dssp_structure_list = np.array(['H','B', 'E', 'G', 'I','T', 'S','-'])
        ss = np.stack(g.graph["dssp_df"].loc[processed_dssp_df.index].ss.apply(lambda x: (dssp_structure_list==x)*1).values)
        x_t = np.concatenate([x_t,ss,processed_dssp_df.values],1)
    residue_features = torch.tensor(x_t)

    mean = residue_features.mean(dim = 0)
    std = residue_features.std(dim = 0) + 1e-10
    
    final_data = (residue_features - mean) / std

    prot_dict['x'] = final_data
    prot_dict['Rname2nind'] = Rname2nind
    prot_dict['Rind2nind'] = Rind2nind
    #* edge feature
    kinds = np.array(['peptide_bond', 'hydrogen_bond', 'ionic', 'aromatic_sulphur', 'hydrophobic', 'cation_pi'])
    edge, edge_attr = [], []
    for k, v in g.edges().items():
        edge.append([Rname2nind[k[0]], Rname2nind[k[1]]])
        edge_attr.append(torch.tensor(np.isin(kinds, np.array(list(v['kind'])))))

    prot_dict['edge_index'] = torch.tensor(edge).T
    prot_dict['edge_attr'] = torch.stack(edge_attr).clone().detach().float()
    return prot_dict
