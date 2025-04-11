import sys, os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))

import multiprocessing
from joblib import Parallel, delayed
from urllib import request
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem import AllChem

import torch
import torch.nn.functional as F

import numpy as np
import pandas as pd

allowable_features = {
    'possible_atomic_num_list' : list(range(1, 119)) + ['misc'],
    'possible_chirality_list' : [
        'CHI_UNSPECIFIED',
        'CHI_TETRAHEDRAL_CW',
        'CHI_TETRAHEDRAL_CCW',
        'CHI_OTHER',
        'misc'
    ],
    'possible_degree_list' : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 'misc'],
    'possible_formal_charge_list' : [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 'misc'],
    'possible_numH_list' : [0, 1, 2, 3, 4, 5, 6, 7, 8, 'misc'],
    'possible_number_radical_e_list': [0, 1, 2, 3, 4, 'misc'],
    'possible_hybridization_list' : [
        'SP', 'SP2', 'SP3', 'SP3D', 'SP3D2', 'misc'
        ],
    'possible_is_aromatic_list': [False, True],
    'possible_is_in_ring_list': [False, True],
    'possible_bond_type_list' : [
        'SINGLE',
        'DOUBLE',
        'TRIPLE',
        'AROMATIC',
        'misc'
    ],
    'possible_bond_stereo_list': [
        'STEREONONE',
        'STEREOZ',
        'STEREOE',
        'STEREOCIS',
        'STEREOTRANS',
        'STEREOANY',
    ], 
    'possible_is_conjugated_list': [False, True],
    
    'possible_bond_dirs' : [ 
        Chem.rdchem.BondDir.NONE,
        Chem.rdchem.BondDir.BEGINDASH, # new add
        Chem.rdchem.BondDir.BEGINWEDGE, # new add
        Chem.rdchem.BondDir.ENDUPRIGHT,
        Chem.rdchem.BondDir.ENDDOWNRIGHT,
        Chem.rdchem.BondDir.EITHERDOUBLE, # new add
    ]
}

def safe_index(l, e):
    """
    Return index of element e in list l. If e is not present, return the last index
    """
    try:
        return l.index(e)
    except:
        return len(l) - 1

def get_mol_features(mol):
    atom_features_list, edges_list, edge_features_list = list(), list(), list()
    
    for atom in mol.GetAtoms():
        atom_feature = [
            safe_index(allowable_features['possible_atomic_num_list'], atom.GetAtomicNum()),
            safe_index(allowable_features['possible_chirality_list'], str(atom.GetChiralTag())),
            safe_index(allowable_features['possible_degree_list'], atom.GetTotalDegree()),
            safe_index(allowable_features['possible_formal_charge_list'], atom.GetFormalCharge()),
            safe_index(allowable_features['possible_numH_list'], atom.GetTotalNumHs()),
            safe_index(allowable_features['possible_number_radical_e_list'], atom.GetNumRadicalElectrons()),
            safe_index(allowable_features['possible_hybridization_list'], str(atom.GetHybridization())),
            allowable_features['possible_is_aromatic_list'].index(atom.GetIsAromatic()),
            allowable_features['possible_is_in_ring_list'].index(atom.IsInRing()),
        ]

        atom_features_list.append(atom_feature)
   
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()        
        j = bond.GetEndAtomIdx()
        edge_feature = [
                safe_index(allowable_features['possible_bond_type_list'], str(bond.GetBondType())),
                allowable_features['possible_bond_stereo_list'].index(str(bond.GetStereo())),
                allowable_features['possible_is_conjugated_list'].index(bond.GetIsConjugated()),
                allowable_features['possible_bond_dirs'].index(bond.GetBondDir())
            ]
        
        # add edges in both directions
        edges_list.append((i, j))
        edge_features_list.append(edge_feature)
        edges_list.append((j, i))
        edge_features_list.append(edge_feature)
    
    # Graph connectivity in COO format with shape [2, num_edges]    
    edge_index = torch.tensor(edges_list, dtype=torch.long).T

    if edge_index.size()[0] == 0:
        return 0, 0, 0, 0
    
    edge_features = torch.tensor(edge_features_list, dtype=torch.long)

    return atom_features_list, edge_index, edge_features, len(edges_list)

def graph_construct_compound(lig_code,sdf_path, force_reload=False):
    e_check = get_raw_compound(lig_code,sdf_path, force_reload=force_reload)
    assert e_check, f'Download not possible:{sdf_path}'
    suppl = Chem.SDMolSupplier(sdf_path, removeHs = True)
    mol = next(iter(suppl))
    # mol = Chem.AddHs(mol)
    n_atoms = len(mol.GetAtoms())
    atom_features_list, edge_index, edge_features, n_edges = get_mol_features(mol)
    if atom_features_list == 0:
        print('Features not exist error:',sdf_path)
        return
    data_dict = {'mol_ids':lig_code,
                'n_atoms':torch.tensor(n_atoms, dtype=torch.long),
                'edge_index':edge_index,
                'atom_features':torch.tensor(atom_features_list),
                'edge_features':edge_features
                }
    return data_dict

def get_raw_compound(code,sdf_path, url='https://files.rcsb.org/ligands/download/', force_reload=False):
    values = 1
    if not os.path.isfile(sdf_path) and not force_reload:
        sdf_url = os.path.join(url, f"{code}_ideal.sdf")
        values = request.urlretrieve(sdf_url, sdf_path)
    return values

def get_compound_dict(code, compound_dir, force_reload=False):
    save_file_path = os.path.join(compound_dir,f'processed/{code}.pt')
    sdf_path = os.path.join(compound_dir,f'raw/{code}_ideal.sdf')
    if os.path.isfile(save_file_path) and not force_reload:
        data_dict = torch.load(save_file_path)
    else:
        os.makedirs(os.path.dirname(sdf_path),exist_ok=True)
        os.makedirs(os.path.dirname(save_file_path),exist_ok=True)
        data_dict = graph_construct_compound(code, sdf_path, force_reload=force_reload)
        torch.save(data_dict, save_file_path)
    return data_dict