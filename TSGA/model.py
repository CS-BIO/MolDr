import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool as gmp
from torch_geometric.nn import GATConv, GCNConv
from torch_scatter import scatter_mean


class MolDr(nn.Module):
    def __init__(self, ncellfeat, ndrugfeat, hidden_node, hidden_edge, hidden_triangle, nheads, alpha, sectioncount):
        super(MolDr, self).__init__()
        self.mol_gcn_list1 = nn.ModuleList()
        self.mol_gcn_list2 = nn.ModuleList()
        self.mol_gcn_list3 = nn.ModuleList()
        self.mol_gcn_list4 = nn.ModuleList()
        self.mol_gcn_list5 = nn.ModuleList()
        self.sectioncount = sectioncount
        self.emb = emb(start=0, stop=2, num_gaussians=8)
        for i in range(sectioncount):
            self.mol_gcn_list1.append(GCNConv(ndrugfeat, hidden_node))
            self.mol_gcn_list2.append(GCNConv(hidden_node, hidden_node))
            self.mol_gcn_list3.append(GCNConv(hidden_node, hidden_node))
            self.mol_gcn_list4.append(GCNConv(hidden_node, hidden_node))
            self.mol_gcn_list5.append(GCNConv(hidden_node, hidden_node))

        self.fc1 = nn.Linear(ncellfeat, hidden_node)
        self.fc2 = nn.Linear(hidden_node, hidden_node)
        self.fc3 = nn.Linear(hidden_node, hidden_node)
        self.fc4 = nn.Linear(hidden_node, hidden_node)
        
        self.mol_LNlayer1 = nn.LayerNorm(hidden_node)
        self.mol_LNlayer2 = nn.LayerNorm(hidden_node)
        self.mol_LNlayer3 = nn.LayerNorm(hidden_node)
        self.mol_LNlayer4 = nn.LayerNorm(hidden_node)
        
        self.lin1 = nn.Linear(hidden_node+hidden_node, hidden_node)
        self.lin2 = nn.Linear(hidden_node, hidden_node)
        self.lin3 = nn.Linear(hidden_node, hidden_node)
        self.lin4 = nn.Linear(hidden_node, hidden_node)
        self.lin5 = nn.Linear(hidden_node, hidden_node)

        self.cell_LNlayer1 = nn.LayerNorm(hidden_node)
        self.cell_LNlayer2 = nn.LayerNorm(hidden_node)
        self.cell_LNlayer3 = nn.LayerNorm(hidden_node)
        self.cell_LNlayer4 = nn.LayerNorm(hidden_node)
        self.cell_LNlayer5 = nn.LayerNorm(hidden_node)
        
        self.out = nn.Linear(hidden_node, 1)

        self.edge_myemb1 = emb(0, 2, hidden_edge)
        self.edge_myemb2 = emb(0, 2, hidden_edge)
        self.edge_myemb3 = emb(0, 2, hidden_edge)
        self.edge_myemb4 = emb(0, 2, hidden_edge)
        self.edge_myemb5 = emb(0, 2, hidden_edge)
        self.edge_embarr = [self.edge_myemb1, self.edge_myemb2, self.edge_myemb3, self.edge_myemb4, self.edge_myemb5]

        self.edgelin = nn.Linear(1, hidden_edge)
        self.edgelin1 = nn.Linear(hidden_edge, hidden_edge)
        self.edgelin2 = nn.Linear(hidden_node+hidden_node+hidden_edge, hidden_node)

        self.triangle_myemb1 = emb(0, 2, hidden_triangle)
        self.triangle_myemb2 = emb(0, 2, hidden_triangle)
        self.triangle_myemb3 = emb(0, 2, hidden_triangle)
        self.triangle_myemb4 = emb(0, 2, hidden_triangle)
        self.triangle_myemb5 = emb(0, 2, hidden_triangle)
        self.triangle_embarr = [self.triangle_myemb1, self.triangle_myemb2, self.triangle_myemb3, self.triangle_myemb4, self.triangle_myemb5]

        self.trianglelin = nn.Linear(1, hidden_triangle)
        self.trianglelin1 = nn.Linear(hidden_triangle, hidden_triangle)
        self.trianglelin2 = nn.Linear(hidden_node+hidden_node+hidden_node+hidden_triangle, hidden_node)

        self.catlin = nn.Linear((hidden_node+hidden_node+hidden_node)*sectioncount, hidden_node)
        self.catlin1 = nn.Linear(hidden_node+hidden_edge+hidden_triangle, hidden_node)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()
        self.dropout = nn.Dropout(0.2)

    def forward(self, dataarr, device):
        x_arr = []
        num = 0
        data0 = dataarr[0].to(device)
        cell_idx = data0.cell_idx.view(-1)
        seq = self.rna_seq[cell_idx]
        batch = data0.batch
        for data_ in dataarr:
            data = data_.to(device)
            edge_index, x_initial = data.edge_index, data.x

            edge_info_data, edge_info_index = data.edge_info_data, data.edge_info_index
            triangle_info_data, triangle_info_index = data.triangle_info_data, data.triangle_info_index

            x1 = self.mol_gcn_list1[num](x_initial, edge_index)
            x1 = self.relu(x1)

            e = self.edge_embarr[num](edge_info_data.unsqueeze(1))
            e1 = self.edgelin1(scatter_mean(e, edge_info_index, 0))

            t = self.trianglelin(triangle_info_data.unsqueeze(1))
            length = int(triangle_info_index.shape[0] / 3)
            triangle_info_index = triangle_info_index.view(length, 3)
            t1 = self.trianglelin1(scatter_mean(t, triangle_info_index[:, 0], 0))

            x2 = torch.cat((x1, e1, t1), dim=1)
            x2 = self.catlin1(x2)

            x2 = self.mol_gcn_list2[num](x2, edge_index)
            x2 = self.relu(x2)

            start_node = x2[edge_index[0, :]]
            end_node = x2[edge_index[1, :]]
            e = torch.cat((start_node, end_node, e), dim=1)
            e2 = self.edgelin2(scatter_mean(e, edge_info_index, 0))

            first_node = x2[triangle_info_index[:, 0]]
            second_node = x2[triangle_info_index[:, 1]]
            third_node = x2[triangle_info_index[:, 2]]
            t = torch.cat((first_node, second_node, third_node, t), dim=1)
            t2 = self.trianglelin2(scatter_mean(t, triangle_info_index[:, 0], 0))

            x2 = torch.cat((x2, e2, t2), dim=1)

            x2 = gmp(x2, batch)
            x2 = F.normalize(x2, dim=1)
            num += 1
            x_arr.append(x2)

        x_cat = torch.cat(x_arr, dim=1)
        x_cat = self.catlin(x_cat)

        seq = self.fc1(seq)
        seq = self.relu(seq)
        
        seq = self.fc2(seq)
        seq = self.relu(seq)
        
        seq = self.fc3(seq)
        seq = self.relu(seq)
        
        x_out = F.normalize(x_cat, dim=1)
        seq = F.normalize(seq, dim=1)
        
        feat_ = torch.cat((x_out, seq), dim=1)
        feat_ = self.lin1(feat_)
        feat_ = self.relu(feat_)

        out = self.out(feat_)
        
        return out


class emb(torch.nn.Module):
    def __init__(self, start, stop, num_gaussians=64):
        super(emb, self).__init__()
        offset = torch.linspace(start, stop, num_gaussians)
        self.register_buffer('offset', offset)

    def forward(self, dist):
        dist = dist.view(-1, 1) - self.offset.view(1, -1)
        return torch.exp(-torch.pow(dist, 2))
