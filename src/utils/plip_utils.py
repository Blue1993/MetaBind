import os
import pickle
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
import xml.etree.ElementTree as ET
from Bio.SeqRecord import SeqRecord
from biopandas.pdb import PandasPdb
from Bio import PDB, SeqIO, pairwise2
from Bio.PDB.Polypeptide import PPBuilder
from Bio.PDB.StructureAlignment import StructureAlignment
from Bio.Align import MultipleSeqAlignment

import torch

def extract_seq(structure):
    for model in structure:
        for chain in model:
            ppb = PPBuilder()
            for pp in ppb.build_peptides(chain):
                return pp.get_sequence()

def complex_protein_mapping(complex_path, protein_path):
    parser = PDB.PDBParser(QUIET=True)
    structure1 = parser.get_structure('complex', complex_path)
    structure2 = parser.get_structure('protein', protein_path)
    m1 = structure1[0]
    m2 = structure2[0]
    seq1 = extract_seq(structure1)
    seq2 = extract_seq(structure2)
    alignments = pairwise2.align.globalxx(seq1, seq2)
    seqA, seqB = SeqRecord(alignments[0][0]), SeqRecord(alignments[0][1])
    alignment = MultipleSeqAlignment([seqA, seqB])
    struct_align = StructureAlignment(alignment, m1, m2)
    pdb_to_alpha, alpha_to_pdb = struct_align.get_maps()
    pdb_to_alpha_dict = {}
    for k,v in pdb_to_alpha.items():
        pdb_to_alpha_dict[k.id[1]] = None if v is None else v.id[1]-1
    for k,v in pdb_to_alpha_dict.items():
        pv = pdb_to_alpha_dict.get(k-1)
        if v is None and pv is not None:
            v = pv+1
            pdb_to_alpha_dict[k] = None if v in list(pdb_to_alpha_dict.values()) else v
        
    alpha_to_pdb_dict = {}
    for k,v in alpha_to_pdb.items():
        alpha_to_pdb_dict[k.id[1]] = None if v is None else v.id[1]-1
    for k,v in alpha_to_pdb_dict.items():
        pv = alpha_to_pdb_dict.get(k-1)
        if v is None and pv is not None:
            v = pv+1
            alpha_to_pdb_dict[k] = None if v in list(alpha_to_pdb_dict.values()) else v
    return pdb_to_alpha_dict, alpha_to_pdb_dict


def complex_ligand_mapping(complex_path, CID):
    pl1 = PandasPdb().read_pdb(complex_path)
    hetdf = pl1.df['HETATM']
    lig_df = hetdf[hetdf['residue_name']==CID] 
    lig_df = lig_df[lig_df['element_symbol']!='H']
    g_df = lig_df.groupby(by=['chain_id','alt_loc'])
    lig_dict = {}
    for k,v in g_df.groups.items():
        df = g_df.get_group(k)
        i = 0
        for _, row in df.iterrows():
            pdb_ind = row.atom_number
            lig_dict[pdb_ind] = i
            i += 1
    return lig_dict

def get_index_from_plip_xml(CID, plip_path, complex_path):
    tree = ET.parse(plip_path)
    root = tree.getroot()
    plip_results = root.findall('bindingsite')
    plip_result_list = []
    for plip_result in plip_results:
        longname = plip_result.find('identifiers').find('longname').text
        if CID in longname:
            plip_result_list.append(plip_result)
    interact = []
    for plip_result in plip_result_list:
        interactions = plip_result.find('interactions')
        for interaction in interactions:
            interact_type = interaction.tag
            if interact_type == 'hydrophobic_interactions':
                for child in interaction:
                    interact.append([int(child.find('ligcarbonidx').text), int(child.find('resnr').text)])
            elif interact_type == 'hydrogen_bonds':
                for child in interaction:
                    if child.find('protisdon').text=='True':
                        interact.append([int(child.find('acceptoridx').text), int(child.find('resnr').text)])
                    else:
                        interact.append([int(child.find('donoridx').text), int(child.find('resnr').text)])
            elif interact_type == 'water_bridges':
                for child in interaction:
                    if child.find('protisdon').text=='True':
                        interact.append([int(child.find('acceptor_idx').text), int(child.find('resnr').text)])
                    else:
                        interact.append([int(child.find('donor_idx').text), int(child.find('resnr').text)])
            elif interact_type == 'pi_stacks' or interact_type == 'salt_bridges': # and interaction.text is not None:
                for child in interaction:
                    for i in child.find('lig_idx_list'):
                        interact.append([int(i.text), int(child.find('resnr').text)])
            elif interact_type == 'halogen_bonds':
                for child in interaction:
                    interact.append([int(child.find('don_idx').text), int(child.find('resnr').text)])
    return interact

def PLIP_mapping_results(plip_path, protein_path, complex_path, CID):    
    pdb_to_alpha_dict, alpha_to_pdb_dict = complex_protein_mapping(complex_path, protein_path)
    lig_dict = complex_ligand_mapping(complex_path, CID)
    interact = get_index_from_plip_xml(CID, plip_path, complex_path)
    interact_data = []
    interact_data.append((len(set(lig_dict.values())), len(alpha_to_pdb_dict)))
    matrix = np.zeros(interact_data[0])
    for i in interact:
        lind = lig_dict.get(i[0])
        pind = pdb_to_alpha_dict.get(i[1])
        if lind is None or pind is None:
            continue
        matrix[lind, pind] = 1
    interact_data.append(matrix)
    return interact_data


def get_interaction_edge(PLIP_results, residue_map = None):
    if residue_map is None:
        residue_map = [i for i in range(1500)]
    atom_ind = np.array(PLIP_results['atom_element'])!='H'
    atom_name = np.array(PLIP_results['atom_name'])[atom_ind]
    interaction_dict_atom = {}
    for atom_bind in PLIP_results['atom_bond_type']:
        aname, iindex = atom_bind
        aidx = list(np.where(atom_name==aname)[0])
        in_dict = interaction_dict_atom.get(iindex)
        if in_dict == None:
            interaction_dict_atom[iindex] = aidx
        else:
            in_dict += aidx
            interaction_dict_atom[iindex] = in_dict
    interaction_dict = {}
    for atom_bind in PLIP_results['residue_bond_type']:
        aidx, iindex = atom_bind
        aidx = residue_map[int(aidx)]
        if aidx<0: continue
        atoms = interaction_dict_atom.get(iindex)
        interaction_dict[iindex] = torch.tensor([[a, aidx] for a in atoms])
        
    kinds = ['Halogen Bonds', 'Hydrogen Bonds', 'Hydrophobic Interactions', 'Water Bridges', 'pi-Stacking']
    edge = []
    edge_attr = []
    for k, edges in interaction_dict.items():
        kind, _ = k.split('_')
        for e in edges:
            edge.append(e)
            edge_attr.append(torch.tensor(np.isin(kinds, np.array([kind]))))
    return torch.stack(edge).T, torch.stack(edge_attr)
    