
import numpy as np
import torch
from torch_geometric.data import Data
import re
from rdkit import Chem
from rdkit.Chem import AllChem, rdmolops
from torch_geometric.data import Data
import math

Dic_Section = {1: 2, 2: 2.5, 3: 3, 4: 3.5, 5: 4}

def read_edge_and_triangle(drug, section):
    point_arr, _ = get_point_from_smiles(drug)
    distance_arr = CalculateDistance(point_arr)
    edge_data, edge_index = get_edge_info_from_point(distance_arr, Dic_Section[section])
    triangle_data, triangle_index = get_triangle_info_from_dege(distance_arr, point_arr, Dic_Section[section])
    return edge_data, edge_index, triangle_data, triangle_index

def CalculateDistance(drug_adj):
    mat = np.zeros((len(drug_adj), len(drug_adj)), dtype=float)
    adj = np.array(drug_adj).astype(float)
    for i in range(len(drug_adj)):
        for j in range(len(drug_adj)):
            mat[i][j] = np.sqrt(np.sum(np.square(adj[i] - adj[j])))
    return mat

def get_point_from_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=10, useRandomCoords=True)
    statis = Chem.MolToMolBlock(mol)
    info = re.findall(r'(-?\d.\d+)\s+(-?\d.\d+)\s+(-?\d.\d+)\s(\w+)\s+', statis)
    pointarr = np.asarray(info)[:, 0:-1].astype(float)
    return pointarr, info

def get_edge_from_point(arr, value):
    dic = {i: [j for j, x in enumerate(arr[i]) if 0 < x < value] for i in range(len(arr))}
    return dic

def get_edge_info_from_point(arr, value):
    edge_data, edge_index = [], []
    num_atoms = len(arr)
    connected_atoms = set()
    
    for i, row in enumerate(arr):
        for j, x in enumerate(row):
            if 0 < x < value:
                edge_data.append(x)
                edge_index.append(i)
                connected_atoms.add(i)
    
    all_atoms = set(range(num_atoms))
    isolated_atoms = all_atoms - connected_atoms
    
    if isolated_atoms:
        print(f"Found {len(isolated_atoms)} isolated atoms: {isolated_atoms}")
        for atom in isolated_atoms:
            edge_data.append(0)
            edge_index.append(atom)
            print(f"Added self-loop for isolated atom {atom}")
    
    return torch.tensor(edge_data, dtype=torch.float32), torch.tensor(edge_index, dtype=torch.int64)

def search_triangle(dic):
    arr = []
    for i in dic:
        for j in dic[i]:
            for k in dic[j]:
                if k in dic[i]:
                    arr.append([i, j, k])
                    continue
    result = remove_duplicate_items(arr)
    return result

def remove_duplicate_items(arr_data):
    if len(arr_data) == 0:
        return arr_data
    sortarr = np.array(sorted(arr_data))
    result = []
    dic = {}
    arr = []
    unique_values = np.unique(sortarr[:, 0])
    grouped_arrays = {value: sortarr[sortarr[:, 0] == value] for value in unique_values}
    for key, group in grouped_arrays.items():
        dic.clear()
        for data in group:
            arr.clear()
            temp1, temp2, temp3 = data[:3]
            arr.extend(sorted([temp2, temp3]))
            key = tuple(arr)
            if key not in dic:
                dic[key] = temp1
        for data in dic:
            result.append([dic[data], data[0], data[1]])
    return result

def calculate_len_from_point(point0, point1):
    return math.sqrt((point0[0] - point1[0]) ** 2 + (point0[1] - point1[1]) ** 2 + (point0[2] - point1[2]) ** 2)

def calculate_triangle_area(A, B, C):
    a = calculate_len_from_point(B, C)
    b = calculate_len_from_point(C, A)
    c = calculate_len_from_point(A, B)
    area = 0.5 * np.linalg.norm(np.cross(B - A, C - A))
    return area

def get_triangle_info_from_dege(distance_arr, point_arr, value):
    triangle_data, triangle_index = [], []
    dic_edge = get_edge_from_point(distance_arr, value)
    trianglearr = search_triangle(dic_edge)

    for data in trianglearr:
        s = calculate_triangle_area(point_arr[data[0]], point_arr[data[1]], point_arr[data[2]])
        triangle_data.append(s)
        triangle_index.append([data[0], data[1], data[2]])

    if len(trianglearr) > 0:
        count = trianglearr[-1][0]
        value = max(0, len(dic_edge) - 1 - count)
        triangle_index.extend([[i, i, i] for i in range(count + 1, len(dic_edge))])
        triangle_data.extend([0] * value)
    else:
        triangle_index.extend([[i, i, i] for i in range(0, len(dic_edge))])
        triangle_data.extend([0] * len(dic_edge))

    return torch.tensor(triangle_data, dtype=torch.float32), torch.LongTensor(triangle_index)