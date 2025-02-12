import math
import numpy as np
from rdkit import Chem

import torch
import torch_scatter
import torch.nn as nn
from torch.nn import Dropout
import torch.nn.functional as F

from torch_geometric.nn import GATConv, Sequential, JumpingKnowledge, global_add_pool
from torch_geometric.nn.norm import LayerNorm 
from torch_geometric.nn import GATConv, GATv2Conv
from torch_geometric.utils import scatter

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
        Chem.rdchem.BondDir.BEGINDASH,
        Chem.rdchem.BondDir.BEGINWEDGE, 
        Chem.rdchem.BondDir.ENDUPRIGHT,
        Chem.rdchem.BondDir.ENDDOWNRIGHT,
        Chem.rdchem.BondDir.EITHERDOUBLE, 
    ]
}

def get_bond_feature_dims():
    return list(map(len, [
        allowable_features['possible_bond_type_list'],
        allowable_features['possible_bond_stereo_list'],
        allowable_features['possible_is_conjugated_list'],
        allowable_features['possible_bond_dirs']
        ]))

def get_atom_feature_dims():
    return list(map(len, [
        allowable_features['possible_atomic_num_list'],
        allowable_features['possible_chirality_list'],
        allowable_features['possible_degree_list'],
        allowable_features['possible_formal_charge_list'],
        allowable_features['possible_numH_list'],
        allowable_features['possible_number_radical_e_list'],
        allowable_features['possible_hybridization_list'],
        allowable_features['possible_is_aromatic_list'],
        allowable_features['possible_is_in_ring_list']
        ]))
        
class CompoundAtomEncoder(nn.Module):
    def __init__(self, emb_dim, optional_full_atom_features_dims=None):
        super(CompoundAtomEncoder, self).__init__()
        self.atom_embedding_list = torch.nn.ModuleList()

        if optional_full_atom_features_dims is not None:
            full_atom_feature_dims = optional_full_atom_features_dims
        else:
            full_atom_feature_dims = get_atom_feature_dims()
            
        for i, dim in enumerate(full_atom_feature_dims):
            emb = torch.nn.Embedding(dim, emb_dim)
            torch.nn.init.kaiming_uniform_(emb.weight.data, a=math.sqrt(5))
            self.atom_embedding_list.append(emb)
            
    def forward(self, x):
        x = x.long()
        x_embedding = 0
        
        for i in range(x.shape[1]):
            x_embedding += self.atom_embedding_list[i](x[:,i])
            
        return x_embedding 

class CompoundBondEncoder(nn.Module):
    def __init__(self, emb_dim):
        super(CompoundBondEncoder, self).__init__()
        full_bond_feature_dims = get_bond_feature_dims()
        self.bond_embedding_list = torch.nn.ModuleList()
        
        for i, dim in enumerate(full_bond_feature_dims):
            emb = torch.nn.Embedding(dim+1, emb_dim)
            torch.nn.init.kaiming_uniform_(emb.weight.data, a=math.sqrt(5))
            self.bond_embedding_list.append(emb)
            
    def forward(self, edge_attr):
        edge_attr = edge_attr.long()
        bond_embedding = 0
        
        for i in range(edge_attr.shape[1]):
            bond_embedding += self.bond_embedding_list[i](edge_attr[:, i])
            
        return bond_embedding

class CompoundEncoder(nn.Module):
    def __init__(self, atom_dim, edge_dim, hidden_dim, num_heads, dropout, device):
        super().__init__()
       
        self.node_embedding = CompoundAtomEncoder(atom_dim)
        self.edge_embedding = CompoundBondEncoder(edge_dim)
        self.dropout = dropout
        self.device = device
        
        self.gnn = Sequential('x, edge_index, edge_attr, batch', [
                                        (GATv2Conv(32, hidden_dim//num_heads, heads=num_heads, edge_dim=edge_dim), 'x, edge_index, edge_attr -> x1'),
                                        (LayerNorm(hidden_dim), 'x1, batch -> x1'),
                                        (nn.LeakyReLU(), 'x1 -> x1'),
                                        (Dropout(p=self.dropout), 'x1 -> x1'),
                                        (GATv2Conv(hidden_dim, hidden_dim//num_heads, heads=num_heads, edge_dim=edge_dim,dropout=dropout), 'x1, edge_index, edge_attr -> x2'),
                                        (LayerNorm(hidden_dim), 'x2, batch -> x2'),
                                        (nn.LeakyReLU(), 'x2 -> x2'),
                                        (Dropout(p=self.dropout), 'x2 -> x2'),
                                        (GATv2Conv(hidden_dim, hidden_dim//num_heads, heads=num_heads, edge_dim=edge_dim,dropout=dropout), 'x2, edge_index, edge_attr -> x3'),
                                        (LayerNorm(hidden_dim), 'x3, batch -> x3'),
                                        (nn.LeakyReLU(), 'x3 -> x3'),
                                        (Dropout(p=self.dropout), 'x3 -> x3'),
                                        (GATv2Conv(hidden_dim, hidden_dim//num_heads, heads=num_heads, edge_dim=edge_dim,dropout=dropout), 'x3, edge_index, edge_attr -> x4'),
                                        (LayerNorm(hidden_dim), 'x4, batch -> x4'),
                                        (nn.LeakyReLU(), 'x4 -> x4'),
                                        (Dropout(p=self.dropout), 'x4 -> x4'),
                                        (lambda x1, x2, x3, x4: [x1, x2, x3, x4], 'x1, x2, x3, x4 -> xs'),
                                        (JumpingKnowledge("lstm",channels=hidden_dim, num_layers=4), 'xs -> x'),
                                    ])

    def forward(self, x, edge_index, edge_attr, batch_index):
        x = self.node_embedding(x) 
        edge_attr = self.edge_embedding(edge_attr.to(self.device))
        x = self.gnn(x, edge_index = edge_index, edge_attr = edge_attr, batch = batch_index)
        
        return x, edge_attr
        
class ProteinEncoder(nn.Module):
    def __init__(self, edge_dim, hidden_dim, num_heads, dropout, device):
        super(ProteinEncoder, self).__init__()
        self.edge_embedding = nn.Linear(6, edge_dim, bias = False)
        self.dropout = dropout
        self.device = device
        
        self.gnn = Sequential('x, edge_index, edge_attr, batch', [
                                        (GATv2Conv(107, hidden_dim//num_heads, heads=num_heads, edge_dim=edge_dim), 'x, edge_index, edge_attr -> x1'),
                                        (LayerNorm(hidden_dim), 'x1, batch -> x1'),
                                        (nn.LeakyReLU(), 'x1 -> x1'),
                                        (Dropout(p=self.dropout), 'x1 -> x1'),
                                        (GATv2Conv(hidden_dim, hidden_dim//num_heads, heads=num_heads, edge_dim=edge_dim,dropout=dropout), 'x1, edge_index, edge_attr -> x2'),
                                        (LayerNorm(hidden_dim), 'x2, batch -> x2'),
                                        (nn.LeakyReLU(), 'x2 -> x2'),
                                        (Dropout(p=self.dropout), 'x2 -> x2'),
                                        (GATv2Conv(hidden_dim, hidden_dim//num_heads, heads=num_heads, edge_dim=edge_dim,dropout=dropout), 'x2, edge_index, edge_attr -> x3'),
                                        (LayerNorm(hidden_dim), 'x3, batch -> x3'),
                                        (nn.LeakyReLU(), 'x3 -> x3'),
                                        (Dropout(p=self.dropout), 'x3 -> x3'),
                                        (GATv2Conv(hidden_dim, hidden_dim//num_heads, heads=num_heads, edge_dim=edge_dim,dropout=dropout), 'x3, edge_index, edge_attr -> x4'),
                                        (LayerNorm(hidden_dim), 'x4, batch -> x4'),
                                        (nn.LeakyReLU(), 'x4 -> x4'),
                                        (Dropout(p=self.dropout), 'x4 -> x4'),
                                        (lambda x1, x2, x3, x4: [x1, x2, x3, x4], 'x1, x2, x3, x4 -> xs'),
                                        (JumpingKnowledge("lstm",channels=hidden_dim, num_layers=4), 'xs -> x'),
                                    ])
                                    
    def forward(self,x, edge_index, edge_attr, batch_index):
        edge_attr = self.edge_embedding(edge_attr.to(self.device))
        x = self.gnn(x, edge_index = edge_index, edge_attr = edge_attr, batch = batch_index)
        
        return x, edge_attr

class IndepedentEncoders(nn.Module):
    def __init__(self, compound_atom_dim, compound_bond_dim, compound_hidden_dim, compound_num_head, compound_dropout,
                        protein_bond_dim, protein_hidden_dim, protein_num_head, protein_dropout, device):
        super(IndepedentEncoders, self).__init__()
        self.vec_dim = protein_hidden_dim+compound_hidden_dim
        self.device=device
        self.compound_edge_type = ('compound','to','compound')
        self.protein_edge_type = ('protein','to','protein')
        self.compound_embedding = CompoundEncoder(compound_atom_dim, compound_bond_dim, compound_hidden_dim, compound_num_head, compound_dropout, device)
        self.protein_embedding = ProteinEncoder(protein_bond_dim, protein_hidden_dim, protein_num_head, protein_dropout, device)
        
    def forward(self, data):
        x_dict, edge_index_dict, edge_attr_dict = data.x_dict, data.edge_index_dict, data.edge_attr_dict
        batch_dict = {'compound':data['compound'].batch, 'protein':data['protein'].batch}
        x_dict['compound'], edge_attr_dict[self.compound_edge_type] = self.compound_embedding(x_dict['compound'],edge_index_dict[self.compound_edge_type],edge_attr_dict[self.compound_edge_type], batch_dict['compound'])
        x_dict['protein'], edge_attr_dict[self.protein_edge_type] = self.protein_embedding(x_dict['protein'], edge_index_dict[self.protein_edge_type],edge_attr_dict[self.protein_edge_type], batch_dict['protein'])
        
        return x_dict, edge_index_dict, edge_attr_dict
        
class MetaBind(nn.Module):
    def __init__(self, IndepedentEncoders, BindingEnvironmentEncoder, dropout, device):
        super().__init__()
        self.IndepedentEncoders = IndepedentEncoders
        self.BindingEnvironmentEncoder = BindingEnvironmentEncoder
        self.device = device
        self.regressor = nn.Sequential(
            nn.Linear(384, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, data):
        x_dict, edge_index_dict, edge_attr_dict = self.IndepedentEncoders(data)
        compound_representations, protein_representations = global_add_pool(x_dict['compound'], data['compound'].batch), global_add_pool(x_dict['protein'], data['protein'].batch)
        dae_representations = self.BindingEnvironmentEncoder(x_dict, edge_attr_dict, data)
        
        #dae_representations, pre_interaction_features, post_interaction_features, interaction_batch = self.BindingEnvironmentEncoder(x_dict, edge_attr_dict, data)
        #compound_representations, protein_representations = global_add_pool(x_dict['compound'], data['compound'].batch), global_add_pool(x_dict['protein'], data['protein'].batch)
        #pre_interaction_representations, post_interaction_representations = global_add_pool(pre_interaction_features, interaction_batch), global_add_pool(post_interaction_features, interaction_batch)
        complex_representations = torch.cat([compound_representations, protein_representations, dae_representations], dim = -1)

        predictions = self.regressor(complex_representations)
        
        return predictions

class BindingEnvironmentEncoder(nn.Module):
    def __init__(self, interaction_node_dim, interaction_edge_dim, num_att_heads, dae_out_dim, dropout, device):
        super().__init__()
        self.interaction_node_dim = interaction_node_dim
        self.interaction_edge_dim = interaction_edge_dim
        self.num_att_heads = num_att_heads
        self.dae_out_dim = dae_out_dim
        self.device = device
        self.dropout = nn.Dropout(dropout)
        
        self.protein_node_convert_layer = nn.Linear(128, self.interaction_node_dim)
        self.compound_node_convert_layers = nn.Linear(128, self.interaction_node_dim)
        self.protein_edge_convert_layer = nn.Linear(16, self.interaction_edge_dim)
        self.compound_edge_convert_layer = nn.Linear(16, self.interaction_edge_dim)
        self.protein_to_compound_edge_convert_layer = nn.Linear(5, self.interaction_edge_dim)
        self.compound_to_protein_edge_convert_layer = nn.Linear(5, self.interaction_edge_dim)
        
        self.intra_metapath_encoder1 = IntraMetpathEncoder(self.interaction_node_dim, self.num_att_heads, dropout, self.device)
        self.inter_metapath_encoder1 = InterMetapathEncoder(self.interaction_node_dim, dropout, self.device)
        
        self.intra_metapath_encoder2 = IntraMetpathEncoder(self.interaction_node_dim, self.num_att_heads, dropout, self.device)
        self.inter_metapath_encoder2 = InterMetapathEncoder(self.interaction_node_dim, dropout, self.device)
        
        self.difference_aware_encoder = DifferenceAwareEncoder(self.interaction_node_dim, self.dae_out_dim, self.num_att_heads, dropout, self.device)

    def forward(self, x_dict, edge_attr_dict, data):
        
        ## Extract protein subgraphs
        protein_subgraph_node_idx = self.extract_subgraph_node_index(data['subgraph_protein_idx'].x, data['subgraph_protein_idx'].batch, data['protein'].batch)
        protein_subgraph_node_vectors = x_dict['protein'][protein_subgraph_node_idx] 
        protein_subgraph_node_vectors = self.protein_node_convert_layer(protein_subgraph_node_vectors) 
        protein_subgraph_node_vectors = self.dropout(protein_subgraph_node_vectors)
        
        protein_subgraph_edge_idx = self.extract_subgraph_edge_index(data['subgraph_protein_edge_idx'].x, data['subgraph_protein_edge_idx'].batch, data.num_protein_edges)
        protein_subgraph_edge_attributes = edge_attr_dict[('protein','to','protein')][protein_subgraph_edge_idx] 
        protein_subgraph_edge_attributes = self.protein_edge_convert_layer(protein_subgraph_edge_attributes) 
        protein_subgraph_edge_attributes = self.dropout(protein_subgraph_edge_attributes)

        ## Extract compound subgraph
        compound_subgraph_node_idx = self.extract_subgraph_node_index(data['subgraph_compound_idx'].x, data['subgraph_compound_idx'].batch, data['compound'].batch)
        compound_subgraph_node_vectors = x_dict['compound'][compound_subgraph_node_idx] 
        compound_subgraph_node_vectors = self.compound_node_convert_layers(compound_subgraph_node_vectors)
        compound_subgraph_node_vectors = self.dropout(compound_subgraph_node_vectors)
        
        compound_subgraph_edge_idx = self.extract_subgraph_edge_index(data['subgraph_compound_edge_idx'].x, data['subgraph_compound_edge_idx'].batch, data.num_compound_edges)
        compound_subgraph_edge_attributes = edge_attr_dict[('compound','to','compound')][compound_subgraph_edge_idx] 
        compound_subgraph_edge_attributes = self.compound_edge_convert_layer(compound_subgraph_edge_attributes) 
        compound_subgraph_edge_attributes = self.dropout(compound_subgraph_edge_attributes)
        
        ## Extract protein-to-compound edges
        protein_to_compound_edge_idx = self.extract_subgraph_edge_index(data['subgraph_protein_to_compound_edge_idx'].x, data['subgraph_protein_to_compound_edge_idx'].batch, data.num_protein_to_compound_edges)
        protein_to_compound_edge_attributes = edge_attr_dict[('protein','to','compound')][protein_to_compound_edge_idx] 
        protein_to_compound_edge_attributes = self.protein_to_compound_edge_convert_layer(protein_to_compound_edge_attributes) 
        protein_to_compound_edge_attributes = self.dropout(protein_to_compound_edge_attributes)

        ## Extract compound-to-protein edges
        compound_to_protein_edge_idx = self.extract_subgraph_edge_index(data['subgraph_compound_to_protein_edge_idx'].x, data['subgraph_compound_to_protein_edge_idx'].batch, data.num_compound_to_protein_edges)
        compound_to_protein_edge_attributes = edge_attr_dict[('compound','to','protein')][compound_to_protein_edge_idx] 
        compound_to_protein_edge_attributes = self.compound_to_protein_edge_convert_layer(compound_to_protein_edge_attributes) 
        compound_to_protein_edge_attributes = self.dropout(compound_to_protein_edge_attributes)
        
        ## Merged nodes 
        subgraph_node_vectors, subgraph_node_batch, subgraph_protein_idx, subgraph_compound_idx = self.stacked_nodes(protein_subgraph_node_vectors, compound_subgraph_node_vectors, data['subgraph_protein_idx'].batch.unique(), data['subgraph_protein_idx'].batch, data['subgraph_compound_idx'].batch)
        pre_interaction_features = subgraph_node_vectors.clone()
        
        ## Merged edges
        subgraph_edge_attributes, subgraph_edge_batch = self.stacked_edges(protein_subgraph_edge_attributes, compound_subgraph_edge_attributes, protein_to_compound_edge_attributes, compound_to_protein_edge_attributes,
                                                data['subgraph_protein_edge_idx'].batch, data['subgraph_compound_edge_idx'].batch,
                                                data['subgraph_protein_to_compound_edge_idx'].batch, data['subgraph_compound_to_protein_edge_idx'].batch)

        ## Get metpath index
        metapath1_instance_idx, metapath2_instance_idx, metapath3_instance_idx = self.get_metapath_instance_index(data['metapath1'].x, data['metapath1'].batch,
                                                                                                        data['metapath2'].x, data['metapath2'].batch,
                                                                                                        data['metapath3'].x, data['metapath3'].batch,
                                                                                                        subgraph_node_batch, subgraph_edge_batch)
        
        metapath1_start_node_idx, metapath2_start_node_idx, metapath3_start_node_idx = metapath1_instance_idx[:,0], metapath2_instance_idx[:,0], metapath3_instance_idx[:,0]
        
        ## First binding environment encoder  
        metapath1_instance_vectors, metapath2_instance_vectors, metapath3_instance_vectors = self.get_metapath_instance_vectors(metapath1_instance_idx, metapath2_instance_idx, metapath3_instance_idx,
                                                    subgraph_node_vectors, subgraph_edge_attributes)
                         
        # Intra-metapath aggregation           
        intra_metapath1_vectors = self.intra_metapath_encoder1(subgraph_node_vectors, metapath1_instance_vectors, metapath1_start_node_idx, node_max_idx = subgraph_node_vectors.size()[0], metapath_idx = 0)
        intra_metapath2_vectors = self.intra_metapath_encoder1(subgraph_node_vectors, metapath2_instance_vectors, metapath2_start_node_idx, node_max_idx = subgraph_node_vectors.size()[0], metapath_idx = 1)
        intra_metapath3_vectors = self.intra_metapath_encoder1(subgraph_node_vectors, metapath3_instance_vectors, metapath3_start_node_idx, node_max_idx = subgraph_node_vectors.size()[0], metapath_idx = 2)

        # Inter-metapath aggregation
        inter_metapath_vectors, update_node_idx = self.inter_metapath_encoder1(subgraph_node_batch, subgraph_protein_idx, subgraph_compound_idx,
                                                        torch.unique(metapath1_start_node_idx), intra_metapath1_vectors,
                                                        torch.unique(metapath2_start_node_idx), intra_metapath2_vectors,
                                                        torch.unique(metapath3_start_node_idx), intra_metapath3_vectors)

        ## Node update
        subgraph_node_vectors[update_node_idx] = inter_metapath_vectors
        
        ## Second binding environment encoder 
        metapath1_instance_vectors, metapath2_instance_vectors, metapath3_instance_vectors = self.get_metapath_instance_vectors(metapath1_instance_idx, metapath2_instance_idx, metapath3_instance_idx,
                                                    subgraph_node_vectors, subgraph_edge_attributes)
                         
        ## Intra-metapath aggregation           
        intra_metapath1_vectors = self.intra_metapath_encoder2(subgraph_node_vectors, metapath1_instance_vectors, metapath1_start_node_idx, node_max_idx = subgraph_node_vectors.size()[0], metapath_idx = 0)
        intra_metapath2_vectors = self.intra_metapath_encoder2(subgraph_node_vectors, metapath2_instance_vectors, metapath2_start_node_idx, node_max_idx = subgraph_node_vectors.size()[0], metapath_idx = 1)
        intra_metapath3_vectors = self.intra_metapath_encoder2(subgraph_node_vectors, metapath3_instance_vectors, metapath3_start_node_idx, node_max_idx = subgraph_node_vectors.size()[0], metapath_idx = 2)

        # Inter-metapath aggregation
        inter_metapath_vectors, update_node_idx = self.inter_metapath_encoder2(subgraph_node_batch, subgraph_protein_idx, subgraph_compound_idx,
                                                        torch.unique(metapath1_start_node_idx), intra_metapath1_vectors,
                                                        torch.unique(metapath2_start_node_idx), intra_metapath2_vectors,
                                                        torch.unique(metapath3_start_node_idx), intra_metapath3_vectors)
        # Node update
        subgraph_node_vectors[update_node_idx] = inter_metapath_vectors
        
        ## Difference aware encoder
        dae_representations = self.difference_aware_encoder(subgraph_node_vectors[update_node_idx], pre_interaction_features[update_node_idx], subgraph_node_batch[update_node_idx])

        #return dae_representations, pre_interaction_features[update_node_idx], subgraph_node_vectors[update_node_idx], subgraph_node_batch[update_node_idx]
        return dae_representations

        
    def get_metapath_instance_vectors(self, metapath1_instance, metapath2_instance, metapath3_instance, subgraph_nodes, subgraph_edge_attributes):
        
        metapath1_vectors = torch.zeros((metapath1_instance.size()[0], 3, subgraph_nodes.size(1))).to(self.device)
        metapath2_vectors = torch.zeros((metapath2_instance.size()[0], 5, subgraph_nodes.size(1))).to(self.device)
        metapath3_vectors = torch.zeros((metapath3_instance.size()[0], 7, subgraph_nodes.size(1))).to(self.device)
        
        metapath1_vectors[:, 0, :] = subgraph_nodes[metapath1_instance[:, 0]]
        metapath1_vectors[:, 1, :] = subgraph_edge_attributes[metapath1_instance[:, 1]]
        metapath1_vectors[:, 2, :] = subgraph_nodes[metapath1_instance[:, 2]]
        
        metapath2_vectors[:, 0, :] = subgraph_nodes[metapath2_instance[:, 0]]
        metapath2_vectors[:, 1, :] = subgraph_edge_attributes[metapath2_instance[:, 1]]
        metapath2_vectors[:, 2, :] = subgraph_nodes[metapath2_instance[:, 2]]
        metapath2_vectors[:, 3, :] = subgraph_edge_attributes[metapath2_instance[:, 3]]
        metapath2_vectors[:, 4, :] = subgraph_nodes[metapath2_instance[:, 4]]
        
        metapath3_vectors[:, 0, :] = subgraph_nodes[metapath3_instance[:, 0]]
        metapath3_vectors[:, 1, :] = subgraph_edge_attributes[metapath3_instance[:, 1]]
        metapath3_vectors[:, 2, :] = subgraph_nodes[metapath3_instance[:, 2]]
        metapath3_vectors[:, 3, :] = subgraph_edge_attributes[metapath3_instance[:, 3]]
        metapath3_vectors[:, 4, :] = subgraph_nodes[metapath3_instance[:, 4]]
        metapath3_vectors[:, 5, :] = subgraph_edge_attributes[metapath3_instance[:, 5]]
        metapath3_vectors[:, 6, :] = subgraph_nodes[metapath3_instance[:, 6]]
        
        return metapath1_vectors, metapath2_vectors, metapath3_vectors
       
    def get_metapath_instance_index(self, metapath1_instance, metapath1_batch, metapath2_instance, metapath2_batch,
                                        metapath3_instance, metapath3_batch, subgraph_node_batch, subgraph_edge_batch):
        
        unique_node_subgraph_idx, node_counts = torch.unique(subgraph_node_batch, return_counts = True)
        unique_edge_subgraph_idx, edge_counts = torch.unique(subgraph_edge_batch, return_counts = True)
        
        node_offsets = torch.zeros_like(node_counts).to(self.device)
        edge_offsets = torch.zeros_like(edge_counts).to(self.device)
        
        node_offsets[1:] = torch.cumsum(node_counts[:-1], dim = 0)
        edge_offsets[1:] = torch.cumsum(edge_counts[:-1], dim = 0)
        
        adjust_metapath1_instance = metapath1_instance.clone()
        adjust_metapath1_instance[:, 0] = metapath1_instance[:, 0] + node_offsets[metapath1_batch]
        adjust_metapath1_instance[:, 1] = metapath1_instance[:, 1] + edge_offsets[metapath1_batch]
        adjust_metapath1_instance[:, 2] = metapath1_instance[:, 2] + node_offsets[metapath1_batch]

        adjust_metapath2_instance = metapath2_instance.clone()
        adjust_metapath2_instance[:, 0] = metapath2_instance[:, 0] + node_offsets[metapath2_batch]
        adjust_metapath2_instance[:, 1] = metapath2_instance[:, 1] + edge_offsets[metapath2_batch]
        adjust_metapath2_instance[:, 2] = metapath2_instance[:, 2] + node_offsets[metapath2_batch]
        adjust_metapath2_instance[:, 3] = metapath2_instance[:, 3] + edge_offsets[metapath2_batch]
        adjust_metapath2_instance[:, 4] = metapath2_instance[:, 4] + node_offsets[metapath2_batch]

        adjust_metapath3_instance = metapath3_instance.clone()
        adjust_metapath3_instance[:, 0] = metapath3_instance[:, 0] + node_offsets[metapath3_batch]
        adjust_metapath3_instance[:, 1] = metapath3_instance[:, 1] + edge_offsets[metapath3_batch]
        adjust_metapath3_instance[:, 2] = metapath3_instance[:, 2] + node_offsets[metapath3_batch]
        adjust_metapath3_instance[:, 3] = metapath3_instance[:, 3] + edge_offsets[metapath3_batch]
        adjust_metapath3_instance[:, 4] = metapath3_instance[:, 4] + node_offsets[metapath3_batch]
        adjust_metapath3_instance[:, 5] = metapath3_instance[:, 5] + edge_offsets[metapath3_batch]
        adjust_metapath3_instance[:, 6] = metapath3_instance[:, 6] + node_offsets[metapath3_batch]

        return adjust_metapath1_instance, adjust_metapath2_instance, adjust_metapath3_instance

    def stacked_edges(self, protein_subgraph_edge_attributes, compound_subgraph_edge_attributes,
                        protein_to_compound_edge_attributes, compound_to_protein_edge_attributes, 
                            protein_subgraph_edge_batch, compound_subgraph_edge_batch,
                                protein_to_compound_edge_batch, compound_to_protein_edge_batch):
        
        protein_subgraph_edge_size, compound_subgraph_edge_size, protein_to_compound_edge_size, compound_to_protein_edge_size = protein_subgraph_edge_attributes.size(0), compound_subgraph_edge_attributes.size(0), \
                                        protein_to_compound_edge_attributes.size(0), compound_to_protein_edge_attributes.size(0)
        
        total_edges = protein_subgraph_edge_size + compound_subgraph_edge_size + protein_to_compound_edge_size + compound_to_protein_edge_size
        
        stacked_edge_attributes = torch.zeros((total_edges, protein_subgraph_edge_attributes.size(1)), device = self.device)
        stacked_edge_batch = torch.zeros(total_edges, dtype = torch.long, device = self.device)
        
        offset = 0 
        unique_subgraph_ids = protein_subgraph_edge_batch.unique()
        
        for subgraph_id in unique_subgraph_ids:
            protein_edges = protein_subgraph_edge_attributes[protein_subgraph_edge_batch == subgraph_id]
            compound_edges = compound_subgraph_edge_attributes[compound_subgraph_edge_batch == subgraph_id]
            protein_to_compound_edges = protein_to_compound_edge_attributes[protein_to_compound_edge_batch == subgraph_id]
            compound_to_protein_edges = compound_to_protein_edge_attributes[compound_to_protein_edge_batch == subgraph_id]

            subgraph_edges = torch.cat([protein_edges, compound_edges, protein_to_compound_edges, compound_to_protein_edges], dim=0)

            stacked_edge_attributes[offset:offset + subgraph_edges.size(0)] = subgraph_edges

            stacked_edge_batch[offset:offset + subgraph_edges.size(0)] = subgraph_id

            offset += subgraph_edges.size(0)
            
        return stacked_edge_attributes, stacked_edge_batch

    def stacked_nodes(self, protein_subgraph_node_features, compound_subgraph_node_features, 
                        unique_subgraph_idx, protein_subgraph_batch, compound_subgraph_batch):
        
        total_protein_size, total_compound_size = protein_subgraph_node_features.size(0), compound_subgraph_node_features.size(0)
        total_nodes = total_protein_size + total_compound_size
        stacked_features = torch.zeros((total_nodes, protein_subgraph_node_features.size(1)), device=self.device)
        stacked_batch = torch.zeros(total_nodes, dtype=torch.long, device=self.device)
        
        subgraph_protein_node_idx = torch.zeros(total_protein_size, dtype=torch.long, device=self.device)
        subgraph_compound_node_idx = torch.zeros(total_compound_size, dtype=torch.long, device=self.device)
    
        offset, protein_offset, compound_offset = 0, 0, 0
        
        for graph_id in unique_subgraph_idx:
            
            protein_mask = (protein_subgraph_batch == graph_id)
            compound_mask = (compound_subgraph_batch == graph_id)
            
            protein_rows = protein_subgraph_node_features[protein_mask]
            compound_rows = compound_subgraph_node_features[compound_mask]
            
            protein_row_size, compound_row_size = protein_rows.size(0), compound_rows.size(0)
            
            stacked_features[offset:offset + protein_row_size] = protein_rows
            stacked_features[offset + protein_row_size:offset + protein_row_size + compound_row_size] = compound_rows
            stacked_batch[offset:offset + protein_row_size + compound_row_size] = graph_id
            
            subgraph_protein_node_idx[protein_offset:protein_offset + protein_row_size] = torch.arange(offset, offset + protein_row_size, device=self.device)
            subgraph_compound_node_idx[compound_offset:compound_offset + compound_row_size] = torch.arange(offset + protein_row_size, offset + protein_row_size + compound_row_size, device=self.device)
            
            offset += protein_row_size + compound_row_size
            protein_offset += protein_row_size
            compound_offset += compound_row_size
            
        return stacked_features, stacked_batch, subgraph_protein_node_idx, subgraph_compound_node_idx
    
    def extract_subgraph_edge_index(self, subgraph_edge_idx, subgraph_edge_batch, edge_counts):
        cumulative_offsets = torch.cumsum(edge_counts, dim = 0) - edge_counts
        relabel_subgraph_edge_idx = subgraph_edge_idx + cumulative_offsets[subgraph_edge_batch]
        
        return relabel_subgraph_edge_idx
        
    def extract_subgraph_node_index(self, subgraph_node_idx, subgraph_node_batch, graph_node_batch): # verified
        unique_batch_idx, counts = graph_node_batch.unique(return_counts = True) 
        cumulative_offsets = torch.cumsum(counts, dim = 0) - counts
        relabel_subgraph_node_idx = subgraph_node_idx + cumulative_offsets[subgraph_node_batch]
        
        return relabel_subgraph_node_idx

class IntraMetpathEncoder(nn.Module):
    def __init__(self, hidden_dim, num_att_heads, dropout, device):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_att_heads = num_att_heads
        self.head_dim = hidden_dim // num_att_heads
        self.device = device
        self.dropout = nn.Dropout(dropout)

        assert hidden_dim % num_att_heads == 0, "hidden_dim must be divisible by num_att_heads"

        self.intermediate_encoder = RelationalRotationEncoder(self.hidden_dim, dropout)
        
        self.metapath1_att_weights = torch.nn.Parameter(
                                        torch.empty(2 * self.head_dim, self.num_att_heads, 1, device = self.device)
                                        )
        torch.nn.init.kaiming_uniform_(self.metapath1_att_weights, a=math.sqrt(5)) 

        self.metapath2_att_weights = torch.nn.Parameter(
                                        torch.empty(2 * self.head_dim, self.num_att_heads, 1, device = self.device)
                                        )
        torch.nn.init.kaiming_uniform_(self.metapath2_att_weights, a=math.sqrt(5))  

        self.metapath3_att_weights = torch.nn.Parameter(
                                        torch.empty(2 * self.head_dim, self.num_att_heads, 1, device = self.device)
                                        )
        torch.nn.init.kaiming_uniform_(self.metapath3_att_weights, a=math.sqrt(5)) 

        self.att_activation = nn.LeakyReLU()
        self.activation = nn.GELU()

    def forward(self, subgraph_node_vectors, metapath_vectors, start_node_idx, node_max_idx, metapath_idx):
    
        intermediate_output = self.intermediate_encoder(metapath_vectors)

        # Extract start node info
        start_node_vectors = subgraph_node_vectors[start_node_idx]

        # Split into multi-heads
        start_node_vectors = start_node_vectors.view(-1, self.num_att_heads, self.head_dim)  
        intermediate_output = intermediate_output.view(-1, self.num_att_heads, self.head_dim)
        
        # Concate start node vectors and intermediate vectors 
        combined_features = torch.cat([start_node_vectors, intermediate_output], dim = 2) 

        # Calculate attention scores
        attention_scores = list()
        if metapath_idx == 0:
            att_weight_layer = self.metapath1_att_weights
        elif metapath_idx == 1:
            att_weight_layer = self.metapath2_att_weights
        else:
            att_weight_layer = self.metapath3_att_weights

        attention_scores = torch.einsum('bhd,dhf->bhf',combined_features, att_weight_layer)
        attention_scores = self.att_activation(attention_scores).exp()

        group_sum = scatter(attention_scores.squeeze(2), start_node_idx, dim = 0, reduce = "add", dim_size = node_max_idx)
        softmax_weights = attention_scores / group_sum[start_node_idx].unsqueeze(2)

        # Weighted sum for each head
        weighted_gru_output = intermediate_output * softmax_weights  

        group_sum = scatter(weighted_gru_output.view(-1, self.num_att_heads * self.head_dim), start_node_idx, dim = 0, reduce = "add", dim_size = node_max_idx)

        final_outputs = self.activation(group_sum)
        final_outputs = self.dropout(final_outputs)

        return final_outputs

class InterMetapathEncoder(nn.Module):
    def __init__(self, hidden_dim, dropout, device): 
        super().__init__()
        self.hidden_dim = hidden_dim
        self.protein_node_layers = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.compound_node_layers = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.device = device 
        self.dropout = nn.Dropout(dropout)

        self.protein_att_weights = nn.Parameter(
                                    torch.empty(self.hidden_dim, 1, device = self.device)
                                    )
        nn.init.kaiming_uniform_(self.protein_att_weights, a=math.sqrt(5)) 

        self.compound_att_weights = nn.Parameter(
                                    torch.empty(self.hidden_dim, 1, device = self.device)
                                    )
        nn.init.kaiming_uniform_(self.compound_att_weights, a=math.sqrt(5)) 

        self.activation = nn.GELU()
                                             
    def forward(self, subgraph_node_batch, subgraph_protein_idx, subgraph_compound_idx,
                metapath1_node_idx, metapath1_node_vectors,
                metapath2_node_idx, metapath2_node_vectors,
                metapath3_node_idx, metapath3_node_vectors):
        
        all_node_idx = torch.cat([metapath1_node_idx, metapath2_node_idx, metapath3_node_idx]).unique()

        # Calculate type sepecific metapath vector 
        avg_metapath1_protein, avg_metapath1_compound = self.compute_group_average(subgraph_node_batch, subgraph_protein_idx, subgraph_compound_idx, metapath1_node_vectors, metapath1_node_idx)
        avg_metapath2_protein, avg_metapath2_compound = self.compute_group_average(subgraph_node_batch, subgraph_protein_idx, subgraph_compound_idx, metapath2_node_vectors, metapath2_node_idx)
        avg_metapath3_protein, avg_metapath3_compound = self.compute_group_average(subgraph_node_batch, subgraph_protein_idx, subgraph_compound_idx, metapath3_node_vectors, metapath3_node_idx)

        # Calculate attention weights
        avg_protein = torch.stack([avg_metapath1_protein, avg_metapath2_protein, avg_metapath3_protein], dim = 1)
        protein_att_scores =  torch.einsum('bnd,dk->bnk', avg_protein, self.protein_att_weights)
        protein_att_scores = protein_att_scores.squeeze(-1)
        protein_att_weights = torch.softmax(protein_att_scores, dim=1)
        
        avg_compound = torch.stack([avg_metapath1_compound, avg_metapath2_compound, avg_metapath3_compound], dim=1)
        compound_att_scores = torch.einsum('bnd,dk->bnk', avg_compound, self.compound_att_weights)
        compound_att_scores = compound_att_scores.squeeze(-1)
        compound_att_weights = torch.softmax(compound_att_scores, dim=1)

        # Gather the relevant vectors and weights for each node's subgraph 
        protein_att_weights = protein_att_weights[subgraph_node_batch]
        compound_att_weights = compound_att_weights[subgraph_node_batch]

        def create_source_node_mask(size, source_idx):
            mask = torch.zeros(size, dtype = torch.bool).to(self.device)
            mask[source_idx] = True
            return mask 

        protein_node_mask, compound_node_mask = create_source_node_mask(metapath1_node_vectors.size()[0], subgraph_protein_idx), create_source_node_mask(metapath1_node_vectors.size()[0], subgraph_compound_idx)

        update_nodes = (metapath1_node_vectors * protein_att_weights[:, 0:1] * protein_node_mask.unsqueeze(1)) + \
                        (metapath2_node_vectors * protein_att_weights[:, 1:2] * protein_node_mask.unsqueeze(1)) + \
                            (metapath3_node_vectors * protein_att_weights[:, 2:3] * protein_node_mask.unsqueeze(1)) + \
                                (metapath1_node_vectors * compound_att_weights[:, 0:1] * compound_node_mask.unsqueeze(1)) + \
                                    (metapath2_node_vectors * compound_att_weights[:, 1:2] * compound_node_mask.unsqueeze(1)) + \
                                        (metapath3_node_vectors * compound_att_weights[:, 2:3] * compound_node_mask.unsqueeze(1))

        update_nodes = update_nodes[all_node_idx]
        update_nodes = self.dropout(update_nodes)

        return update_nodes, all_node_idx

    def compute_group_average(self, subgraph_node_batch, subgraph_protein_node_idx, subgraph_compound_node_idx, metapath_node_vectors, metapath_node_idx):

        is_protein = subgraph_protein_node_idx[torch.isin(subgraph_protein_node_idx, metapath_node_idx)]
        is_compound = subgraph_compound_node_idx[torch.isin(subgraph_compound_node_idx, metapath_node_idx)]
        
        # Protein group sums
        protein_nodes = self.protein_node_layers(metapath_node_vectors[is_protein])
        protein_nodes = self.activation(protein_nodes)
        protein_nodes = self.dropout(protein_nodes)
        
        # Compound group sums
        compound_nodes = self.compound_node_layers(metapath_node_vectors[is_compound])
        compound_nodes = self.activation(compound_nodes)
        compound_nodes = self.dropout(compound_nodes)

        protein_group_mean = scatter(protein_nodes, subgraph_node_batch[is_protein],  dim = 0, reduce = "mean", dim_size = subgraph_node_batch.max().item() + 1)
        compound_group_mean = scatter(compound_nodes, subgraph_node_batch[is_compound], dim = 0, reduce = "mean", dim_size = subgraph_node_batch.max().item() + 1)

        return protein_group_mean, compound_group_mean

class RelationalRotationEncoder(nn.Module):
    def __init__(self, input_dim, dropout):
        super(RelationalRotationEncoder, self).__init__()
        self.input_dim = input_dim
        self.relation_embeddings = nn.Embedding(3, input_dim)
        torch.nn.init.kaiming_uniform_(self.relation_embeddings.weight, a=math.sqrt(5)) 
        
        self.node_linear = nn.Linear(input_dim, input_dim)
        self.edge_linear = nn.Linear(input_dim, input_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, metapath_matrix):
        B, N, H = metapath_matrix.shape
        assert N % 2 == 1, "Metapath should alternate between nodes and edges, starting with a node."

        # Initialize the encoded vector with the start node
        encoded_vector = metapath_matrix[:, 0, :] 

        # Process edges and nodes alternately
        for i in range(1, N, 2):  # Start at the first edge
            edge = metapath_matrix[:, i, :] 
            next_node = metapath_matrix[:, i + 1, :]

            relation_index = torch.tensor((i - 1) // 2, dtype=torch.long, device=metapath_matrix.device)
            relation_emb = self.relation_embeddings(relation_index)

            relation_emb = relation_emb.unsqueeze(0).expand(B, -1)
            
            rotated_vector = encoded_vector * torch.cos(relation_emb) + edge * torch.sin(relation_emb)
            
            combined = rotated_vector + self.edge_linear(next_node)
            encoded_vector = self.activation(self.node_linear(combined))
            encoded_vector = self.dropout(encoded_vector)
            
        return encoded_vector

class DifferenceAwareEncoder(nn.Module):
    def __init__(self, in_hidden_dim, out_hidden_dim, num_att_heads, dropout, device):
        super().__init__()
        self.in_hidden_dim = in_hidden_dim
        self.out_hidden_dim = out_hidden_dim
        
        self.num_att_heads = num_att_heads
        self.head_dim = self.in_hidden_dim // num_att_heads
        self.device = device
        assert self.in_hidden_dim % num_att_heads == 0, "hidden_dim must be divisible by num_att_heads"
        self.dropout = nn.Dropout(dropout)

        self.att_weights = torch.nn.Parameter(
                                        torch.empty(self.head_dim, self.num_att_heads, 1, device = self.device)
                                        )
        torch.nn.init.kaiming_uniform_(self.att_weights, a=math.sqrt(5)) 
        
        self.query_key_layer = nn.Linear(self.in_hidden_dim, self.in_hidden_dim)
        self.value_layer = nn.Linear(self.in_hidden_dim, self.out_hidden_dim)

    def forward(self, subgraph_pre_node_vectors, subgraph_post_node_vectors, batch_index):

        query_key_vectors = (subgraph_post_node_vectors - subgraph_pre_node_vectors)
        query_key_vectors = self.query_key_layer(query_key_vectors)
        query_key_vectors = self.dropout(query_key_vectors)
        query_key_vectors = query_key_vectors.view(-1, self.num_att_heads, self.head_dim)
        
        value_vectors = self.value_layer(subgraph_post_node_vectors - subgraph_pre_node_vectors)
        value_vectors = self.dropout(value_vectors)
        value_vectors = value_vectors.view(-1, self.num_att_heads, self.head_dim * 2)
        
        # Calculate attention scores
        attention_scores = torch.einsum('bhd,dhf->bhf', query_key_vectors, self.att_weights)
        attention_scores =  attention_scores.exp()
        
        group_sum = scatter(attention_scores.squeeze(2), batch_index, dim = 0, reduce = "add", dim_size = batch_index.max().item() + 1)
        softmax_weights = attention_scores / group_sum[batch_index].unsqueeze(2)

        # Weighted sum for each head
        weighted_diff_node_output = value_vectors * softmax_weights

        group_sum = scatter(weighted_diff_node_output.view(-1, self.num_att_heads * self.head_dim * 2), batch_index, dim = 0, reduce = "add", dim_size = batch_index.max().item() + 1)

        final_outputs = self.dropout(group_sum)

        return final_outputs