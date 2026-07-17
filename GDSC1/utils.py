import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.decomposition import TruncatedSVD, KernelPCA
from sklearn.preprocessing import scale
import csv
import re
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import AllChem
from torch_geometric.data import Data
import os
import json
from sklearn.preprocessing import StandardScaler
from processdata import get_edge_info_from_point, get_triangle_info_from_dege
import pandas as pd

dic_section_min = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
dic_section_max = {1: 2, 2: 2.5, 3: 3, 4: 3.5, 5: 4}

def calculate_atoms_adj(smiles, section=1):
    # xyz, info = Get_Point_From_Smiles(smiles)
    
    xyz, info = Get_Point_From_Smiles(smiles, protocol="etkdg_mmff")
    adjacent = calculate_distance(xyz)
    atoms = np.asarray(info)[:, -1]
    
    min_val = dic_section_min[section]
    max_val = dic_section_max[section]
    
    adj = torch.LongTensor(np.asarray(np.where((adjacent > min_val) & (adjacent < max_val))))
    num_atoms = len(atoms)
    adj = handle_isolated_nodes(adj, num_atoms)
    
    new_adj = np.where((adjacent <= min_val) | (adjacent >= max_val), 0, adjacent)
    features = calculate_feature(new_adj, atoms)
    
    edge_data, edge_index = get_edge_info_from_point(adjacent, dic_section_max[section])
    triangle_data, triangle_index = get_triangle_info_from_dege(adjacent, xyz, dic_section_max[section])
    
    return adj, features, edge_data, edge_index, triangle_data, triangle_index

def handle_isolated_nodes(adj, num_atoms):
    connected_nodes = set(adj[0].tolist() + adj[1].tolist())
    all_nodes = set(range(num_atoms))
    isolated_nodes = all_nodes - connected_nodes
    
    if len(isolated_nodes) == 0:
        return adj
    
    print(f"Found {len(isolated_nodes)} isolated nodes: {isolated_nodes}")
    
    isolated_nodes_list = list(isolated_nodes)
    if isolated_nodes_list:
        self_loop_tensor = torch.LongTensor([isolated_nodes_list, isolated_nodes_list])
        adj = torch.cat([adj, self_loop_tensor], dim=1)
        print(f"Added self-loop connections for isolated nodes: {isolated_nodes_list}")
    
    return adj

def calculate_feature(dis_mat, all_atoms):
    feat_mat = np.zeros((len(all_atoms), 62), dtype=float)
    
    for a in range(len(dis_mat[0, :])):
        for b in range(len(dis_mat[:, 0])):
            if dis_mat[a][b] == 0:
                continue
                
            if all_atoms[b] == 'C':
                if dis_mat[a][b] >= 10:
                    feat_mat[a, 18] += 1
                else:
                    feat_mat[a, int((dis_mat[a, b] - 1) * 2)] += 1
            elif all_atoms[b] == 'H':
                if dis_mat[a][b] >= 10:
                    feat_mat[a, 37] += 1
                else:
                    feat_mat[a, 19 + int((dis_mat[a, b] - 1) * 2)] += 1
            elif all_atoms[b] == 'O':
                if dis_mat[a][b] < 2.5:
                    feat_mat[a, 38] += 1
                elif dis_mat[a][b] < 5:
                    feat_mat[a, 39] += 1
                elif dis_mat[a][b] < 7.5:
                    feat_mat[a, 40] += 1
                else:
                    feat_mat[a, 41] += 1
            elif all_atoms[b] == 'N':
                if dis_mat[a][b] <= 2.5:
                    feat_mat[a, 42] += 1
                elif dis_mat[a][b] < 5:
                    feat_mat[a, 43] += 1
                elif dis_mat[a][b] < 7.5:
                    feat_mat[a, 44] += 1
                else:
                    feat_mat[a, 45] += 1
            elif all_atoms[b] == 'P':
                if dis_mat[a][b] < 5:
                    feat_mat[a, 46] += 1
                else:
                    feat_mat[a, 47] += 1
            elif all_atoms[b] == 'Cl' or all_atoms[a] == 'CL':
                if dis_mat[a][b] < 5:
                    feat_mat[a, 48] += 1
                else:
                    feat_mat[a, 49] += 1
            elif all_atoms[b] == 'F':
                if dis_mat[a][b] < 5:
                    feat_mat[a, 50] += 1
                else:
                    feat_mat[a, 51] += 1
            elif all_atoms[b] == 'Br':
                if dis_mat[a][b] < 5:
                    feat_mat[a, 52] += 1
                else:
                    feat_mat[a, 53] += 1
            elif all_atoms[b] == 'S':
                if dis_mat[a][b] < 5:
                    feat_mat[a, 54] += 1
                else:
                    feat_mat[a, 55] += 1
            elif all_atoms[b] == 'Si':
                if dis_mat[a][b] < 5:
                    feat_mat[a, 56] += 1
                else:
                    feat_mat[a, 57] += 1
            elif all_atoms[b] == 'I':
                if dis_mat[a][b] < 5:
                    feat_mat[a, 58] += 1
                else:
                    feat_mat[a, 59] += 1
            else:
                if dis_mat[a][b] < 5:
                    feat_mat[a, 60] += 1
                else:
                    feat_mat[a, 61] += 1
    
    return feat_mat

def calculate_distance(drug_adj):
    mat = np.zeros((len(drug_adj), len(drug_adj)), dtype=float)
    adj = np.array(drug_adj).astype(float)
    
    for i in range(len(drug_adj)):
        for j in range(len(drug_adj)):
            mat[i][j] = np.sqrt(np.sum(np.square(adj[i] - adj[j])))
    
    return mat

# def Get_Point_From_Smiles(smiles):
#     mol = Chem.MolFromSmiles(smiles)
#     mol = Chem.AddHs(mol)
#     AllChem.EmbedMolecule(mol, randomSeed=10, useRandomCoords=True)
#     statis = Chem.MolToMolBlock(mol)
#     info = re.findall(r'(-?\d.\d+)\s+(-?\d.\d+)\s+(-?\d.\d+)\s(\w+)\s+', statis)
#     pointarr = np.asarray(info)[:, 0:-1].astype(float)
#     return pointarr, info

def Get_Point_From_Smiles(smiles, protocol="multi_lowest", seed=10, num_confs=20):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    mol = Chem.AddHs(mol)

    if protocol == "random":
        status = AllChem.EmbedMolecule(mol, randomSeed=seed, useRandomCoords=True)
        if status != 0:
            status = AllChem.EmbedMolecule(mol, randomSeed=seed)
        conf_id = 0

    elif protocol == "etkdg":
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        status = AllChem.EmbedMolecule(mol, params)
        if status != 0:
            status = AllChem.EmbedMolecule(mol, randomSeed=seed, useRandomCoords=True)
        conf_id = 0

    elif protocol == "etkdg_mmff":
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
    
        status = AllChem.EmbedMolecule(mol, params)
    
        if status != 0:
            status = AllChem.EmbedMolecule(
                mol,
                randomSeed=seed,
                useRandomCoords=True
            )
    
        if status != 0:
            Chem.RemoveStereochemistry(mol)
            status = AllChem.EmbedMolecule(
                mol,
                randomSeed=seed,
                useRandomCoords=True
            )
    
        if status != 0:
            raise ValueError(f"ETKDG-MMFF conformer generation failed for SMILES: {smiles}")
    
        conf_id = 0
    
        try:
            if AllChem.MMFFHasAllMoleculeParams(mol):
                AllChem.MMFFOptimizeMolecule(mol, confId=conf_id)
            else:
                AllChem.UFFOptimizeMolecule(mol, confId=conf_id)
        except Exception as e:
            print(f"Warning: force-field optimization failed for SMILES: {smiles}. Error: {e}")

    elif protocol == "multi_lowest":
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, params=params))

        if len(conf_ids) == 0:
            status = AllChem.EmbedMolecule(mol, randomSeed=seed, useRandomCoords=True)
            if status != 0:
                raise ValueError(f"Conformer generation failed for SMILES: {smiles}")
            conf_id = 0
        else:
            energies = []
            if AllChem.MMFFHasAllMoleculeParams(mol):
                results = AllChem.MMFFOptimizeMoleculeConfs(mol)
            else:
                results = AllChem.UFFOptimizeMoleculeConfs(mol)

            for cid, result in zip(conf_ids, results):
                not_converged, energy = result
                energies.append((energy, cid))

            conf_id = min(energies, key=lambda x: x[0])[1]

    else:
        raise ValueError(f"Unknown conformer protocol: {protocol}")

    conf = mol.GetConformer(conf_id)
    pointarr = []
    info = []

    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        pos = conf.GetAtomPosition(idx)
        symbol = atom.GetSymbol()
        pointarr.append([pos.x, pos.y, pos.z])
        info.append([pos.x, pos.y, pos.z, symbol])

    pointarr = np.asarray(pointarr, dtype=float)
    return pointarr, info


def load_rnaseq_data(path, filename):
    skip_header = 1
    rnaseq = np.genfromtxt(f"{path}{filename}", delimiter=',', skip_header=skip_header, dtype=str)
    rnaseq = np.char.replace(rnaseq, '"', '')
    
    return rnaseq

def preprocess_and_reduce_dimensions(rnaseq, cell_lines, n_components=128):
    rnaseq = multiomics_fusion(rnaseq, cell_lines)
    
    scaler = StandardScaler()
    ret = scaler.fit_transform(rnaseq)
    
    return ret

def load_and_process_drug_labels(path, filename):
    with open(f"{path}{filename}", 'r') as file:
        lablefile = list(csv.reader(file))
    
    drug_cell_lable = [row[:1] + row[2:4] + row[6:7] for row in lablefile[1:] if row[6] != 'NA']
    
    return np.array(drug_cell_lable)

def load_and_process_drug_labels_by_num(path, filename, num):
    with open(f"{path}{filename}", 'r') as file:
        lablefile = list(csv.reader(file))
    
    drug_cell_lable = [row[0:num] for row in lablefile[1:]]
    
    return np.array(drug_cell_lable)

def multiomics_data(section=1):
    path = "./data/GDSC1/"
    
    print("Loading RNA sequencing data")
    rnaseq = load_rnaseq_data(path, "GDSC1_RNAseq.csv")
    cell_lines = list(set(rnaseq[:, 0]))
    
    print("Preprocessing RNA sequencing data and reducing dimensions")
    rnaseq = preprocess_and_reduce_dimensions(rnaseq, cell_lines)
    
    print("Loading and processing drug label data")
    drug_cell_lable = load_and_process_drug_labels_by_num(path, "merged_result.csv", 4)
    
    print("Getting specified section drug information")
    drug_info = get_druginfo(drug_cell_lable, section)
    
    print("Getting drug-cell line-RNA sequencing data graph structure")
    arr_data = get_graph(drug_cell_lable, cell_lines, rnaseq, drug_info, section)
    
    return arr_data

def get_graph(drug_cell_lable, cell, rnaseq, drug_info, section=1):
    cell_dict = {value: idx for idx, value in enumerate(cell)}
    
    arr_data = []
    for i in range(len(drug_cell_lable)):
        index_ = cell_dict[drug_cell_lable[i, 0]]
        rnaseq_ = rnaseq[index_, :]
        
        drug_id = drug_cell_lable[i, 1]
        adj = get_adj_from_druginfo(drug_info, drug_id, section=section)
        features = get_feature_from_druginfo(drug_info, drug_id, section=section)
        edge_data = get_edge_data_from_druginfo(drug_info, drug_id, section=section)
        edge_index = get_edge_index_from_druginfo(drug_info, drug_id, section=section)
        triangle_data = get_triangle_data_from_druginfo(drug_info, drug_id, section=section)
        triangle_index = get_triangle_index_from_druginfo(drug_info, drug_id, section=section)
        
        features = scale(features)
        edge_data = scale(edge_data)
        triangle_data = scale(triangle_data)
        
        graph = Data(
            x=torch.FloatTensor(features),
            edge_index=torch.LongTensor(adj),
            seq=torch.FloatTensor([rnaseq_]),
            y=torch.tensor([float(drug_cell_lable[i, 3])]),
            edge_info_data=torch.FloatTensor(edge_data),
            edge_info_index=torch.LongTensor(edge_index),
            triangle_info_data=torch.FloatTensor(triangle_data),
            triangle_info_index=triangle_index.view(triangle_index.shape[0]*3)
        )
        
        arr_data.append(graph)
    
    return arr_data

def get_druginfo(drug_cell_lable, section=1):
    smiles = list(set(drug_cell_lable[:, 1]))
    drug_info = {}
    
    for i in range(len(smiles)):
        drug_info[smiles[i]] = {}
        adj1, features1, edge_data, edge_index, triangle_data, triangle_index = calculate_atoms_adj(smiles[i], section=section)
        
        keyadj = "adj" + str(section)
        keyfeatures = "features" + str(section)
        key_edge_data = "edge_data" + str(section)
        key_edge_index = "edge_index" + str(section)
        key_triangle_data = "triangle_data" + str(section)
        key_triangle_index = "triangle_index" + str(section)
        
        drug_info[smiles[i]][keyadj] = adj1
        drug_info[smiles[i]][keyfeatures] = features1
        drug_info[smiles[i]][key_edge_data] = edge_data
        drug_info[smiles[i]][key_edge_index] = edge_index
        drug_info[smiles[i]][key_triangle_data] = triangle_data
        drug_info[smiles[i]][key_triangle_index] = triangle_index
    
    return drug_info

def get_adj_from_druginfo(drug_info, smile, section=1):
    keyadj = "adj" + str(section)
    adj = drug_info[smile][keyadj]
    
    return adj

def get_feature_from_druginfo(drug_info, smile, section=1):
    keyfeature = "features" + str(section)
    feature = drug_info[smile][keyfeature]
    
    return feature

def get_edge_data_from_druginfo(drug_info, smile, section=1):
    key_edge_data = "edge_data" + str(section)
    edge_data = drug_info[smile][key_edge_data]
    
    return edge_data

def get_edge_index_from_druginfo(drug_info, smile, section=1):
    key_edge_index = "edge_index" + str(section)
    edge_index = drug_info[smile][key_edge_index]
    
    return edge_index

def get_triangle_data_from_druginfo(drug_info, smile, section=1):
    key_triangle_data = "triangle_data" + str(section)
    triangle_data = drug_info[smile][key_triangle_data]
    
    return triangle_data

def get_triangle_index_from_druginfo(drug_info, smile, section=1):
    key_triangle_index = "triangle_index" + str(section)
    triangle_index = drug_info[smile][key_triangle_index]
    
    return triangle_index

def multiomics_fusion(omics_data, cell_fusion):
    finalomics = []
    cell_index = omics_data[:, 0].tolist()
    
    for cell in cell_fusion:
        index = cell_index.index(cell)
        finalomics.append(np.array(omics_data[index, 1:], dtype=float))
    
    return np.array(finalomics)

def sim_graph(omics_data, cell_number):
    sim_matrix = np.zeros((cell_number, cell_number), dtype=float)
    adj_matrix = np.zeros((cell_number, cell_number), dtype=float)
    
    for i in range(cell_number):
        for j in range(i + 1):
            sim_matrix[i, j] = np.dot(omics_data[i], omics_data[j]) / (np.linalg.norm(omics_data[i]) * np.linalg.norm(omics_data[j]))
            sim_matrix[j, i] = sim_matrix[i, j]
    
    for i in range(cell_number):
        topindex = np.argsort(sim_matrix[i])[-10:]
        for j in topindex:
            adj_matrix[i, j] = 1
    
    return adj_matrix

def check_and_clear_dataset(sectioncount, param_file='data/sectioncount.json', dataset_folder='dataset'):
    os.makedirs(os.path.dirname(param_file), exist_ok=True)
    
    if os.path.exists(param_file):
        with open(param_file, 'r') as file:
            saved_sectioncount = json.load(file)
        
        if saved_sectioncount != sectioncount:
            for filename in os.listdir(dataset_folder):
                file_path = os.path.join(dataset_folder, filename)
                try:
                    if os.path.isfile(file_path) or os.path.islink(file_path):
                        os.unlink(file_path)
                    elif os.path.isdir(file_path):
                        os.rmdir(file_path)
                    print(f'Deleted file: {file_path}')
                except Exception as e:
                    print(f'Failed to delete {file_path}. Reason: {e}')
    
    with open(param_file, 'w') as file:
        json.dump(sectioncount, file)

def mergefile():
    df_csv = pd.read_csv('./data/GDSC1/GDSC1_response.csv')
    df_excel = pd.read_excel('./data/GDSC1/GDSC1_GDSC2_Smiles.xlsx')
    
    print("CSV file columns:", df_csv.columns.tolist())
    print("Excel file columns:", df_excel.columns.tolist())
    
    merged_df = pd.merge(df_csv,
                        df_excel[['drug_names', 'drug_smiles']],
                        left_on='drug_names',
                        right_on='drug_names',
                        how='inner')
    
    desired_order = ['cell_names', 'drug_smiles', 'Unnamed: 0',
                    'LN_IC50', 'drug_names', 'drug_names']
    merged_df = merged_df[desired_order]
    
    print("Merged file columns:", merged_df.columns.tolist())
    print("\nFirst 5 rows of merged data:")
    print(merged_df.head())
    
    merged_df.to_csv('./data/GDSC1/merged_result.csv', index=False)

if __name__ == '__main__':
    mergefile()
