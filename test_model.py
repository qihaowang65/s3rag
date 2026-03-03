import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch import nn
#from beir import util, LoggingHandler
#from beir.datasets.data_loader import GenericDataLoader
import os
import numpy as np 
from tqdm import tqdm
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from datasets import load_dataset
from torch_geometric.utils import get_laplacian, to_dense_adj
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
import pickle
import math
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('-i','--input', type = str, help='Input Training Folder', required=True)
parser.add_argument('-l','--lap', type = int, default=64, help = 'Dimension of Laplacian Encoding')
parser.add_argument('-b','--batch',type = int, default = 16, help = 'Size of Batch')
parser.add_argument('-a','--alpha',type = float, default = 1, help = 'Coefficient for S3PE')
parser.add_argument('-d','--hidden',type = int, default = 768, help = 'hidden dimension')
parser.add_argument('-q','--question',action='store_true',help="Turn on question encoding")

args = vars(parser.parse_args())
question_encoding = args['question']

def compute_lap_pe(n, edge_list, dim=64):
    row = edge_list[0].numpy()
    col = edge_list[1].numpy()
    A = sp.coo_matrix((np.ones(len(row)), (row, col)), shape=(n, n))
    A = A + A.T
    A.data = np.ones_like(A.data)  
    
    deg = np.array(A.sum(axis=1)).flatten()
    D_inv_sqrt = sp.diags(1.0 / np.sqrt(deg + 1e-10))
    L = sp.eye(n) - D_inv_sqrt @ A @ D_inv_sqrt

    eigvals, eigvecs = eigsh(L, k=dim + 1, which='SM')
    return eigvecs[:, 1:]

class S3PE(nn.Module):
    def __init__(self, n, lap_pe_dim=64, hidden_dim=768, alpha = 0.7):
        super().__init__()
        self.proj = nn.Linear(lap_pe_dim, hidden_dim, bias=False) #[n,768]
        pos = torch.arange(0, hidden_dim, dtype=torch.float32) #[768]
        t = torch.arange(n) #[n]
        theta = 1.0 / (10000 ** (pos / hidden_dim)) #[768]  
        theta = torch.outer(t, theta).float() #[n,768]
        self.alpha = alpha
        self.register_buffer('cos_theta', torch.cos(theta), persistent=False) 
        self.register_buffer('sin_theta', torch.sin(theta), persistent=False)

    def forward(self, x, lap_pe):
        lap_proj = self.proj(lap_pe)
        #[n*768] * [n * 768] - [n*768] * [n*768]
        return x * self.cos_theta - self.alpha * lap_proj * self.sin_theta 

def compute_lap_pe_gpu(num_nodes, edge_index, d=64, normalization="sym"):
    edge_index, edge_weight = get_laplacian(edge_index, normalization=normalization, num_nodes=num_nodes)
    L = to_dense_adj(edge_index, edge_attr=edge_weight, max_num_nodes=num_nodes)[0]
    L = L.to('cuda:1')

    eigvals, eigvecs = torch.linalg.eigh(L)
    lap_pe = eigvecs[:, 1:d+1] 

    return lap_pe

def dpr_loss(q_embeddings, p_embeddings, positive_mask):
    """
    q_embeddings: (Q, D)
        # of queries * embedding dimensions
    p_embeddings: (N, D), the list of embeddings of
        # of documents * embedding dimensions
    positive_mask: (Q, N) - bool tensor, True for positives
    """
    sim_scores = torch.matmul(q_embeddings, p_embeddings.T) # (Q, N)
    log_probs = F.log_softmax(sim_scores, dim=1)  # (Q, N)

    pos_mask_float = positive_mask.float()  # [Q, N]
    pos_log_probs = (log_probs * pos_mask_float).sum(dim=1) / pos_mask_float.sum(dim=1)
    loss = -pos_log_probs.mean()
    return loss

'''
class GraphRAG(nn.Module):
    def __init__(self,n_paragraphs,n_dim = 768, n_lap = 64, hidden1 = 384, hidden2 = 384, drop1 = 0.1, drop2 = 0.1, alpha = 0.7, built_in = False):
        super().__init__()
        self.PELayer = S3PE(n_paragraphs, lap_pe_dim= n_lap, alpha = alpha)
        self.conv1 = nn.Linear(n_dim, hidden1)
        self.conv2 = nn.Linear(hidden1,hidden2)
        self.drop1 = nn.Dropout(p=drop1)
        self.drop2 = nn.Dropout(p=drop2)
        self.mlp = nn.Linear(hidden2,n_dim)

    def forward(self,x,lap):
        x = self.PELayer(x,lap)
        x = self.conv1(x)
        x = x.relu()
        x = self.drop1(x)
        x = self.conv2(x)
        x = x.relu()
        x = self.drop2(x)
        x = self.mlp(x)
        return x
'''
class GraphRAG(nn.Module):
    def __init__(self,n_paragraphs,n_dim = 768, n_lap = 64, hidden1 = 384, drop1 = 0.1, drop2 = 0.1, alpha = 0.7, built_in = False):
        super().__init__()
        self.PELayer = S3PE(n_paragraphs, lap_pe_dim= n_lap, alpha = alpha)
        self.conv1 = nn.Linear(n_dim, hidden1)
        self.conv2 = nn.Linear(hidden1,n_dim)
        self.drop1 = nn.Dropout(p=drop1)
        self.drop2 = nn.Dropout(p=drop2)
        self.Q = nn.Linear(n_dim,n_dim)
        self.K = nn.Linear(n_dim,n_dim)
        self.scale = 1/math.sqrt(n_dim)
        self.output =  nn.Sequential(
            nn.Linear(n_dim, 4 * n_dim),
            nn.GELU(),
            nn.Linear(4 * n_dim, n_dim)
        )
        self.question = nn.Sequential(
            nn.Linear(n_dim, 4 * n_dim),
            nn.GELU(),
            nn.Linear(4 * n_dim, n_dim)
        )

    def forward(self,x,lap):
        t = self.PELayer(x,lap)
        t = self.conv1(t)
        t = t.relu()
        t = self.drop1(t)
        t = self.conv2(t)
        t = self.drop2(t)
        out = self.scale * (self.Q(x) @ self.K(x).T) @ t
        out = self.output(out)
        return out
    
    def encode(self,pre):
        return self.question(pre)
    
class RAGQADataset(Dataset):
    def __init__(
        self,
        questions,
        question_token,
        question_mask,
        positive_masks,
        q_embedding,
        answer
    ):
        self.questions = questions
        self.question_token = question_token
        self.question_mask = question_mask
        self.positive_masks = positive_masks
        self.q_embedding = q_embedding
        self.answer = answer

    def __len__(self):
        return self.question_token.size(0)

    def __getitem__(self, idx):
        return (
            self.questions[idx],
            self.question_token[idx],
            self.question_mask[idx],
            self.positive_masks[idx],
            self.q_embedding[idx],
            self.answer[idx]
        )

        
task_folder = args['input']
lapdim = args['lap']
batch = args['batch']
alpha = args['alpha']
hidden = args['hidden']

data = torch.load(os.path.join(task_folder,'GraphText.pt'))
edges = data['edges']
final_embeddings = data['features']
test_dataset = torch.load(os.path.join(task_folder,'test_dataset.pt'),weights_only=False)

test_loader  = DataLoader(test_dataset, batch_size =batch, shuffle=False)

n = len(final_embeddings)
lap = torch.tensor(compute_lap_pe(n,edges,dim=lapdim),dtype=torch.float)
#
model = GraphRAG(n,n_lap=lapdim,alpha=alpha,hidden1=hidden)
model.load_state_dict(torch.load(os.path.join(task_folder,'without.pt')))
device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
vector_db = model(final_embeddings,lap)
vector_db = vector_db.to('cpu')
kvals = [1, 3, 5, 7, 10]
model.to(device=device)

for k in kvals:
    total_queries = 0
    correct_at_k = 0
    mrr_total = 0
    all_topk_preds = [] 

    for batch in test_loader:
        dummy, q, a, pos_mask, query_embeds, dd = batch
        if question_encoding:
            query_embeds = query_embeds.to(device)
            query_embeds = model.encode(query_embeds)
            query_embeds = query_embeds.to('cpu')
        sim_scores = torch.matmul(query_embeds, vector_db.T)

        topk_vals, topk_indices = torch.topk(sim_scores, k=k, dim=1)

        relevant = torch.gather(pos_mask, 1, topk_indices)
        correct = relevant.any(dim=1).float()
        correct_at_k += correct.sum().item()

        ranks = torch.arange(1, k + 1, device=topk_indices.device).expand_as(relevant)
        rr = (relevant * (1.0 / ranks)).max(dim=1).values
        mrr_total += rr.sum().item()

        total_queries += query_embeds.size(0)

        all_topk_preds.extend(topk_indices.cpu().tolist())

    recall_at_k = correct_at_k / total_queries
    mrr_at_k = mrr_total / total_queries

    print(f"Recall@{k}: {recall_at_k:.4f}")
    print(f"MRR@{k}: {mrr_at_k:.4f}")
    save_path = f"s3_{k}.pkl"
    with open(os.path.join(task_folder,save_path), "wb") as f:
        pickle.dump(all_topk_preds, f)