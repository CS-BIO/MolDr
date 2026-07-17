import os
import time
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Variable
from sklearn.metrics import r2_score
from scipy.stats import pearsonr
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from torch.utils.data import Dataset
from utils import check_and_clear_dataset, multiomics_data
from model import MolDr

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=0, help='Random seed.')
parser.add_argument('--epochs', type=int, default=100, help='Number of epochs to train.')
parser.add_argument('--lr', type=float, default=0.0005, help='Initial learning rate.')
parser.add_argument('--batch', type=int, default=128, help='Number of batch size')
parser.add_argument('--hidden_node', type=int, default=512, help='Number of hidden units.')
parser.add_argument('--hidden_edge', type=int, default=8, help='Number of hidden units.')
parser.add_argument('--hidden_triangle', type=int, default=8, help='Number of hidden units.')
parser.add_argument('--alpha', type=float, default=0.2, help='Alpha for the leaky_relu.')
parser.add_argument('--nb_heads', type=int, default=1, help='Number of head attentions.')
parser.add_argument('--patience', type=int, default=15, help='Patience')
parser.add_argument('--sectioncount', type=int, default=2, help='section count')

args = parser.parse_args()

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

if torch.cuda.is_available():
    device = torch.device("cuda:0")
    torch.cuda.manual_seed(args.seed)
else:
    device = torch.device("cpu")

dataset_folder = 'dataset'
if not os.path.exists(dataset_folder):
    os.makedirs(dataset_folder)

sample_set_arr = []

for i in range(1, args.sectioncount + 1):
    pt_path = f'{dataset_folder}/processed_data{i}.pt'
    if not os.path.isfile(pt_path):
        print(f"Generating pt file, {i}")
        set = multiomics_data(section=i)
        sample_set_arr.append(set)
        torch.save(set, pt_path)
    else:
        sample_set_arr.append(torch.load(pt_path))
        print(f"Loading pt file, {i}")

sample_set = sample_set_arr[0]

model = MolDr(ncellfeat=sample_set[0].seq.shape[1],
                  ndrugfeat=sample_set[0].x.shape[1],
                  hidden_node=args.hidden_node,
                  hidden_edge=args.hidden_edge,
                  hidden_triangle=args.hidden_triangle,
                  nheads=args.nb_heads,
                  alpha=args.alpha,
                  sectioncount=args.sectioncount)

optimizer = optim.Adam(model.parameters(), lr=args.lr)
loss_func = nn.MSELoss()
loss_func.to(device)
best_value = [1000, 1]
MHAresult = []

def train(epoch, loader_train, loader_valid):
    t = time.time()
    model.train()
    for idx_, dataload in enumerate(loader_train):
        optimizer.zero_grad()
        y_train = dataload[0].y.to(device)
        y_tpred = model(dataload, device).squeeze()
        loss_train = loss_func(y_tpred, y_train)
        optimizer.zero_grad()
        loss_train.backward()
        optimizer.step()
    
    model.eval()
    loss_valid, RMSE_valid, PCC_valid, R2_valid = [], [], [], []
    pred_valid, true_valid = [], []
    
    for idx_, dataload in enumerate(loader_valid):
        y_valid = dataload[0].y.to(device)
        y_vpred = model(dataload, device).squeeze()
        pred_valid.extend(y_vpred.cpu().detach().numpy())
        true_valid.extend(y_valid.cpu().detach().numpy())
    
    loss_valid = mean_squared_error(true_valid, pred_valid)
    RMSE_valid = np.sqrt(loss_valid)
    MAE_valid = mean_absolute_error(true_valid, pred_valid)
    PCC_valid = pearsonr(true_valid, pred_valid)[0]
    R2_valid = r2_score(true_valid, pred_valid)
    
    pred_train = y_tpred.cpu().detach().numpy()
    true_train = y_train.cpu().detach().numpy()
    RMSE_train = np.sqrt(loss_train.item(), out=None)
    MAE_train = mean_absolute_error(true_train, pred_train)
    R2_train = r2_score(true_train, pred_train)
    PCC_train = pearsonr(true_train, pred_train)[0]
    
    print('Epoch: {:04d}'.format(epoch+1),
          'loss_train: {:.4f}'.format(loss_train.item()),
          'RMSE_train: {:.4f}'.format(RMSE_train),
          'MAE_train: {:.4f}'.format(MAE_train),
          'PCC_train: {:.4f}'.format(PCC_train),
          'R2_train: {:.4f}'.format(R2_train),
          '\t loss_valid: {:.4f}'.format(loss_valid),
          'RMSE_valid: {:.4f}'.format(RMSE_valid),
          'MAE_valid: {:.4f}'.format(MAE_valid),
          'PCC_valid: {:.4f}'.format(PCC_valid),
          'R2_valid: {:.4f}'.format(R2_valid),
          'time: {:.4f}s'.format(time.time() - t))
    
    if RMSE_valid <= best_value[0]:
        best_value[0] = RMSE_valid
        best_value[1] = epoch+1
        torch.save(model.state_dict(), "./output/models.pkl")
    return best_value[1], RMSE_valid

def compute_test(load_test):
    model.eval()
    loss_test, PCC_test, RMSE_test, R2_test = [], [], [], []
    pred_test, true_test = [], []
    
    for idx_, dataload in enumerate(load_test):
        y_test = dataload[0].y.to(device)
        y_pred = model(dataload, device).squeeze()
        pred_test.extend(y_pred.cpu().detach().numpy())
        true_test.extend(y_test.cpu().detach().numpy())
    
    loss_test = mean_squared_error(true_test, pred_test)
    RMSE_test = np.sqrt(loss_test)
    MAE_test = mean_absolute_error(true_test, pred_test)
    PCC_test = pearsonr(true_test, pred_test)[0]
    R2_test = r2_score(true_test, pred_test)
    
    with open("MATDRP1", 'a') as f:
        f.write(str(RMSE_test) + " " + str(MAE_test) + " " + str(PCC_test) + " " + str(R2_test) + "\n")
    
    print("Test set results:",
          "loss= {:.4f}".format(loss_test),
          "RMSE= {:.4f}".format(RMSE_test),
          'MAE= {:.4f}'.format(MAE_test),
          "PCC_test= {:.4f}".format(PCC_test),
          "R2_test= {:.4f}\n".format(R2_test))

class MyDataset(Dataset):
    def __init__(self, datasets):
        self.datasets = datasets
    
    def __len__(self):
        return len(self.datasets[0])
    
    def __getitem__(self, index):
        return tuple(dataset[index] for dataset in self.datasets)

t_total = time.time()
train_set, test_set = train_test_split(np.arange(len(sample_set)), test_size=0.1, random_state=np.random.randint(0, 1000))
train_set, valid_set = train_test_split(train_set, test_size=1/9, random_state=np.random.randint(0, 1000))

index_train_arr = [[sample_set_arr[i][j] for j in train_set] for i in range(len(sample_set_arr))]
index_valid_arr = [[sample_set_arr[i][j] for j in valid_set] for i in range(len(sample_set_arr))]
index_test_arr = [[sample_set_arr[i][j] for j in test_set] for i in range(len(sample_set_arr))]

dataset_train = MyDataset(index_train_arr)
dataset_valid = MyDataset(index_valid_arr)
dataset_test = MyDataset(index_test_arr)

batch_size = args.batch
loader_train = DataLoader(dataset_train, batch_size=batch_size, shuffle=True)
loader_valid = DataLoader(dataset_valid, batch_size=batch_size, shuffle=False)
loader_test = DataLoader(dataset_test, batch_size=batch_size, shuffle=False)

model.to(device)
pcc_valid = [0]
bad_counter = 0
for epoch in range(args.epochs):
    print("epoch======================:", epoch)
    best_epoch, avg_pcc_valid = train(epoch, loader_train, loader_valid)
    pcc_valid.append(avg_pcc_valid)
    
    if abs(pcc_valid[-1] - pcc_valid[-2]) < 0.005:
        bad_counter += 1
    else:
        bad_counter = 0
    
    if bad_counter >= args.patience:
        break

print("Optimization Finished. Total time: {:.4f}s".format(time.time() - t_total))
print('Loading {}th epoch'.format(best_epoch))
model.load_state_dict(torch.load('./output/models.pkl'))
compute_test(loader_test)










