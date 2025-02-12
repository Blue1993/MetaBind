import os
import sys
import copy
import random
import pickle
import graphein
import numpy as np
import pandas as pd
from tqdm import tqdm, trange
from collections import defaultdict

from typing import (
    Any, Callable, Dict,
    Iterable, List, Mapping,
    MutableSequence, Optional, Sequence,
    Tuple, Type, Union
)

from .plip_utils import get_interaction_edge
from .compound_utils import get_compound_dict
from .protein_utils import get_protein_graph, get_prot_dict

import torch
from torch_geometric.utils import *
from torch_geometric.data.data import BaseData
from torch_geometric.utils import k_hop_subgraph
from torch_geometric.data import HeteroData, Data, InMemoryDataset, DataLoader, Batch

class PairDataset(InMemoryDataset):
    def __init__(self, config, data_name, transform=None, pre_filter=None, pre_transform=None, log=True, force_reload=False):
        root = config.root
        self.config = config
        self.data_name = data_name
        super().__init__(root, transform, pre_transform, pre_filter, log, force_reload)
        self.load()
        
    @property
    def raw_file_names(self):
        ## raw_file_formats: ['_DTA_data.tsv', '_info.pkl']
        ## raw_dir_names: ['compound_graph', 'protein_graph']
        raw_file_names = [f'{self.data_name}{s}' for s in self.config.raw_file_formats]
        raw_dir_names = self.config.raw_dir_names
        return raw_file_names+raw_dir_names
        
    @property
    def processed_file_names(self):
        return self.config.processed_file_names

    def download(self):
        pass

    def _download(self):
        pass
        
    @property
    def processed_dir(self) -> str:
        return os.path.join(self.root, f'processed/{self.data_name}/{self.config.process_name}')

    def process(self):
        print('Start dataset processing.')
        self.load_raw_data()
        data_len = len(self.datakeys)
        
        data_list = list()
        self.index_keys = list()
        
        for i in trange(data_len):
            datakey, y = self.datakeys[i], self.y[i]

            graph = self.create_heteroData(datakey, y)
            
            if graph is None:
                print(f"Error in {datakey}")
                continue 
            
            data_list.append(graph)
            self.index_keys.append(i)

        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]  
        self.save(data_list)

    def load_raw_data(self):
        print("Loading raw compound-protein interaciton dataset...")
        self.data_df = pd.read_table(self.raw_paths[0])
        print("Loading raw interaction site data...")
        self.interaction_dicts = pickle.load(open(self.raw_paths[1],'rb'))

        self.data_df['interaction_key'] = self.data_df[self.config.interactions_columns].agg('_'.join, axis=1)
        data = self.data_df[[self.config.compounds_column, self.config.proteins_column, 'interaction_key']]
        ## datakeys: [(compound id, protein id, interaction id),...]
        self.datakeys = list(data.itertuples(name=None))
        
        ## y: Binding affinity labels
        self.y = np.asarray(list(self.data_df[self.config.labels_column]))
        print(f'Dataset size: {len(self.interaction_dicts)}')

        print(f"Loading compound graph...")
        unique_compound = self.data_df[self.config.compounds_column].unique().tolist()
        #self.compound_dicts = {lig_code:torch.load(f'/home/khh0813/hwanhee/MGraphBind/data/raw/compound_graph/processed/{lig_code}.pt') for lig_code in unique_compound}
        self.compound_dicts = {pid:self.load_compound_dict(pid) for pid in tqdm(unique_compound)}
        print(f'Compound counts: {len(self.compound_dicts)}')
        
        print(f"Loading protein graph...")
        unique_protein = self.data_df[self.config.proteins_column].unique().tolist()
        #self.protein_dicts = {protein_id:get_prot_dict(torch.load(f"/home/khh0813/hwanhee/MGraphBind/data/raw/protein_graph/processed/{protein_id}.graphein"), start_idx=1, node_feature_names=self.config.node_feature_names, node_dssp_names=self.config.node_dssp_names) for protein_id in unique_protein}
        self.protein_dicts = {pid:self.load_protein_dict(pid) for pid in tqdm(unique_protein)}
        print(f'Protein counts: {len(self.protein_dicts)}')

    def load_compound_dict(self, lig_code):
        """
        Load compound feature dictionary
        Args:
            lig_code: compound's ID
        Returns
            compound_dict: {'x': node_feature, 'edge_index': edge_index, 'edge_attr': edge_attr}
        """
        try:
            #compound_dict = get_compound_dict(lig_code, "/home/khh0813/ssm6410/MetaBind/data/raw/compound_graph/")
            compound_dict = get_compound_dict(lig_code, self.raw_paths[2])
        
        except:
            #compound_dict = get_compound_dict(lig_code, "/home/khh0813/ssm6410/MetaBind/data/raw/compound_graph/", force_reload=True)
            compound_dict = get_compound_dict(lig_code, self.raw_paths[2], force_reload=True)
        
        return compound_dict

    def load_protein_dict(self, pid, start_idx = 1):
        try:
            #protein_graph = get_protein_graph(pid, "/home/khh0813/ssm6410/MetaBind/data/raw/protein_graph/")
            protein_graph = get_protein_graph(pid, self.raw_paths[3])
        
        except:
            #protein_graph = get_protein_graph(pid, "/home/khh0813/ssm6410/MetaBind/data/raw/protein_graph/", force_reload=True)
            protein_graph = get_protein_graph(pid, self.raw_paths[3], force_reload=True)
        
        protein_dict = get_prot_dict(protein_graph, start_idx=start_idx, node_feature_names=self.config.node_feature_names, node_dssp_names=self.config.node_dssp_names)
        
        return protein_dict

    def create_heteroData(self, datakey, affinity):

        index, lig_code, protein_id, interaction_key = datakey

        compound_graph, protein_graph, interaction_site_dict = self.compound_dicts[lig_code], self.protein_dicts[protein_id], self.interaction_dicts[interaction_key]
        
        ## Make heterograph
        graph = HeteroData()
        graph.IDs = datakey
        
        graph.y = torch.tensor(affinity, dtype = torch.float64)
        graph = self.add_compound_graph(graph, compound_graph)
        graph = self.add_protein_graph(graph, protein_graph)
        graph = self.add_interaction_data(graph, interaction_site_dict, residue_map = protein_graph['Rind2nind'])
        
        ## Define edge types
        edge_types = [
                    ("protein", "to", "protein"),
                    ("compound", "to", "compound"),
                    ("protein", "to", "compound"),
                    ("compound", "to", "protein")
                ]
        
        ## Define edges
        protein_edges = graph[("protein", "to", "protein")].edge_index
        compound_edges = graph[("compound", "to", "compound")].edge_index

        protein_to_compound_edges = graph[("protein", "to", "compound")].edge_index
        compound_to_protein_edges = graph[("compound", "to", "protein")].edge_index

        total_edge_index = torch.cat([
                    protein_edges,
                    compound_edges + graph.n_residue,
                    torch.stack([
                        protein_to_compound_edges[0],
                        protein_to_compound_edges[1] + graph.n_residue], dim = 0),
                    torch.stack([
                        compound_to_protein_edges[0] + graph.n_residue,
                        compound_to_protein_edges[1]], dim = 0),
                ], dim = -1
        )
        
        ## Get start node 
        start_nodes = torch.cat([protein_to_compound_edges[0], compound_edges[0] + graph.n_residue, compound_edges[1] + graph.n_residue, protein_to_compound_edges[1] + graph.n_residue], dim = -1)
        start_nodes = torch.unique(start_nodes)

        ## Extract sub-graph with start nodes
        sub_nodes, sub_edge_index, mapping, edge_mask = k_hop_subgraph(
                node_idx = start_nodes,
                num_hops = 3,
                edge_index = total_edge_index,
                relabel_nodes = True
            )

        ## Get sub-graph node index for protein and compound 
        subgraph_protein_index = sub_nodes[sub_nodes < graph.n_residue]
        subgraph_compound_index = sub_nodes[sub_nodes >= graph.n_residue] - graph.n_residue

        ## Get sub-graph edge attribute index
        num_protein_edges = protein_edges.size(1)
        num_compound_edges = compound_edges.size(1)
        num_protein_to_compound_edges = protein_to_compound_edges.size(1)
        num_compound_to_protein_edges = compound_to_protein_edges.size(1)
        
        protein_edge_range = (0, num_protein_edges)
        compound_edge_range = (protein_edge_range[1], protein_edge_range[1] + num_compound_edges)
        protein_to_compound_edge_range = (
                    compound_edge_range[1],
                    compound_edge_range[1] + num_protein_to_compound_edges)
        compound_to_protein_edge_range = (
                    protein_to_compound_edge_range[1], 
                    protein_to_compound_edge_range[1] + num_compound_to_protein_edges
                    )
         
        def relabel_index(mask, edge_range, base_index = 0):
            edge_index = torch.arange(*edge_range)[mask[edge_range[0]:edge_range[1]]]
            return edge_index - edge_range[0] + base_index
        
        subgraph_protein_edge_attributes_index = relabel_index(edge_mask, protein_edge_range)
        subgraph_compound_edge_attributes_index = relabel_index(edge_mask, compound_edge_range)
        subgraph_protein_to_compound_edge_attributes_index = relabel_index(edge_mask, protein_to_compound_edge_range)
        subgraph_compound_to_protein_edge_attributes_index = relabel_index(edge_mask, compound_to_protein_edge_range)

        ## Extract intermediates and neghibors
        update_nodes = torch.tensor([idx for idx in range(sub_nodes.size()[0])])

        k_hop_neighbors, k_hop_neighbors_edge_index, _, _ = k_hop_subgraph(
                node_idx = update_nodes,
                num_hops = 3,
                edge_index = sub_edge_index,
                relabel_nodes = False
        )

        k_hop_relations = self.extract_k_hop_neighors(update_nodes, sub_edge_index)

        ## Save data
        graph['subgraph_protein_idx'].x = subgraph_protein_index
        graph['subgraph_compound_idx'].x = subgraph_compound_index
        
        graph['subgraph_protein_edge_idx'].x = subgraph_protein_edge_attributes_index
        graph['subgraph_compound_edge_idx'].x = subgraph_compound_edge_attributes_index
        graph['subgraph_protein_to_compound_edge_idx'].x = subgraph_protein_to_compound_edge_attributes_index
        graph['subgraph_compound_to_protein_edge_idx'].x = subgraph_compound_to_protein_edge_attributes_index
        
        graph['metapath1'].x = k_hop_relations[1]
        graph['metapath2'].x = k_hop_relations[2]
        graph['metapath3'].x = k_hop_relations[3]

        graph.num_compound_edges = num_compound_edges
        graph.num_protein_edges = num_protein_edges
        graph.num_protein_to_compound_edges = num_protein_to_compound_edges
        graph.num_compound_to_protein_edges = num_compound_to_protein_edges
        
        return graph

    def extract_k_hop_neighors(self, start_nodes, edge_index, max_hop = 3):
        
        hop_relations = defaultdict(lambda: defaultdict(list))
        node_to_neighbors = defaultdict(list)
        
        for idx, (src, dst) in enumerate(edge_index.T):
            node_to_neighbors[src.item()].append((dst.item(), idx))
        
        def extract_hops_with_trace(start_nodes, node_to_neighbors, max_hop=3):
            for start in start_nodes:
                current_hop_nodes = [(start.item(), None)]  # (current_node, from_node)

                for hop in range(1, max_hop + 1):
                    next_hop_nodes = list()
                    hop_paths = list()

                    for current_node, from_node in current_hop_nodes:
                        for neighbor, edge_idx in node_to_neighbors[current_node]:
                            if from_node is not None and neighbor == from_node:
                                continue

                            if hop == 1:
                                # Include start node, edge, and 1-hop node
                                hop_paths.append([start.item(), edge_idx, neighbor])
                            else:
                                # Extend previous paths
                                for path in hop_relations[start][hop - 1]:
                                    if path[-1] == current_node:
                                        new_path = path + [edge_idx, neighbor]
                                        hop_paths.append(new_path)

                            next_hop_nodes.append((neighbor, current_node))

                    hop_relations[start][hop] = hop_paths
                    current_hop_nodes = next_hop_nodes
                    
        extract_hops_with_trace(start_nodes, node_to_neighbors, max_hop=max_hop)
            
        # Convert to tensors
        hop_tensors = {}
        for hop in range(1, max_hop + 1):
            hop_data = []
            for start, paths in hop_relations.items():
                hop_data.extend(paths[hop])
            if hop_data:
                hop_tensors[hop] = torch.tensor(hop_data, dtype=torch.long)
            else:
                hop_tensors[hop] = torch.empty((0, 2 * hop + 1), dtype=torch.long)

        return hop_tensors   

    def add_compound_graph(self, graph, compound_graph):
        graph.n_atoms = compound_graph['n_atoms']
        graph['compound'].x = compound_graph['atom_features'].clone().detach().float()
        edge_index, edge_attr = torch.LongTensor(compound_graph['edge_index']), compound_graph['edge_features'].float()
        edge_index, edge_attr = remove_self_loops(edge_index, edge_attr=edge_attr)
        graph['compound','to','compound'].edge_index, graph['compound','to','compound'].edge_attr = sort_edge_index(edge_index, edge_attr)
        return graph
        
    def add_protein_graph(self, graph, protein_graph):
        graph.n_residue = protein_graph['n_residue']
        graph['protein'].x = protein_graph['x'].clone().detach().float()
        edge_index, edge_attr = torch.LongTensor(protein_graph['edge_index']), protein_graph['edge_attr'].float()
        edge_index, edge_attr = remove_self_loops(edge_index, edge_attr=edge_attr)
        graph['protein','to','protein'].edge_index, graph['protein','to','protein'].edge_attr = sort_edge_index(edge_index, edge_attr)
        return graph

    def add_interaction_data(self, graph, interaction_site_dict, residue_map):
        plip_edge, plip_edge_attr = get_interaction_edge(interaction_site_dict, residue_map=residue_map)
        edge_index, edge_attr = torch.LongTensor(plip_edge), plip_edge_attr.clone().detach().float()
        edge_index, edge_attr = coalesce(edge_index, edge_attr)
        graph['compound','to','protein'].edge_index, graph['compound','to','protein'].edge_attr = sort_edge_index(edge_index, edge_attr)
        edge_index, edge_attr = torch.LongTensor(torch.stack([edge_index[1],edge_index[0]])), edge_attr.clone().detach().float()
        graph['protein','to','compound'].edge_index, graph['protein','to','compound'].edge_attr = sort_edge_index(edge_index, edge_attr)
        return graph
        
    def save(self, data_list) -> None:
        r"""Saves a list of data objects to the file path :obj:`path`."""
        print(f'Save the processed datasets to {self.processed_paths[0]}')
        data, slices = self.collate(data_list)
        torch.save((data, slices, data.__class__), self.processed_paths[0])
        torch.save((self.index_keys, self.index_keys.__class__), self.processed_paths[1])
    
    def load(self, data_cls: Type[BaseData] = Data) -> None:
        r"""Loads the processed datasets."""
        print(f'Loads the processed datasets from {self.processed_paths[0]}')
        out = torch.load(self.processed_paths[0])
        assert isinstance(out, tuple)
        assert len(out) == 2 or len(out) == 3
        if len(out) == 2:  # Backward compatibility.
            data, self.slices = out
        else:
            data, self.slices, data_cls = out
        if not isinstance(data, dict):  # Backward compatibility.
            self.data = data
        else:
            self.data = data_cls.from_dict(data)
        self.index_keys = torch.load(self.processed_paths[1])

def collate(data_list):
    batchA = Batch.from_data_list([data for data in data_list])
    return batchA  

def seed_worker(worker_id):
    worker_seed = (torch.initial_seed() + worker_id) % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def create_dataset(config_path, data_name, force_reload=False):
    import argparse
    import os
    import yaml
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
    config = argparse.Namespace(**config)
    dataset = PairDataset(config=config, data_name=data_name, force_reload=force_reload)
    return dataset
    
def set_cross_validation_dataloader(FLAGS, force_reload = False):
    
    training = create_dataset(FLAGS.data_config_path, FLAGS.train_dataset, force_reload=force_reload)
    
    fold_index = pickle.load(open(FLAGS.train_dataset_index,'rb'))[FLAGS.fold]
    
    train_dataset = training[fold_index['train']].copy()
    valid_dataset = training[fold_index['val']].copy()
    test_dataset = training[fold_index['test']].copy()
    
    g = torch.Generator()
    g.manual_seed(2024)
    train_loader = torch.utils.data.DataLoader(train_dataset, 
                                               batch_size=FLAGS.batch_size, 
                                               shuffle=True, 
                                               collate_fn=collate,
                                               num_workers=FLAGS.num_workers,
                                               worker_init_fn=seed_worker,
                                               generator=g,
                                               pin_memory = True,
                                               drop_last=True
                                               )
                                               
    g = torch.Generator()
    g.manual_seed(2024)                                   
    valid_loader = torch.utils.data.DataLoader(valid_dataset, 
                                               batch_size=FLAGS.batch_size, 
                                               shuffle=False, 
                                               collate_fn=collate,
                                               num_workers=FLAGS.num_workers,
                                               worker_init_fn=seed_worker,
                                               pin_memory = True,
                                               generator=g,
                                               )

    g = torch.Generator()
    g.manual_seed(2024)                                       
    test_loader = torch.utils.data.DataLoader(test_dataset, 
                                              batch_size=FLAGS.batch_size, 
                                              shuffle=False, 
                                              collate_fn=collate,
                                              num_workers=FLAGS.num_workers,
                                              worker_init_fn=seed_worker,
                                              pin_memory = True,
                                              generator=g,
                                              )

    
    return train_loader, valid_loader, test_loader       

def set_test_dataset_loaders(FLAGS, force_reload = False):

    g = torch.Generator()
    g.manual_seed(2024)
    test_names = FLAGS.test_dataset.split()
    
    testing_loader = {}
    for data_name in test_names:
        dataset = create_dataset(FLAGS.data_config_path, data_name, force_reload=force_reload)
        #dataset = dataset[idx]
        loader = torch.utils.data.DataLoader(dataset,
                                            batch_size=FLAGS.batch_size, 
                                            shuffle=False, 
                                            collate_fn=collate,
                                            num_workers=FLAGS.num_workers,
                                            worker_init_fn=seed_worker,
                                            pin_memory = True,
                                            generator=g,
                                            )
        testing_loader[data_name] = loader
        
    return testing_loader
