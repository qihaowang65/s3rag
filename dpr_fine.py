import torch
import torch.nn.functional as F
import os
import numpy as np 
import sys
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
import pickle
import torch.nn as nn
from tqdm import tqdm

task_folder = sys.argv[1]

class RAGQADataset(torch.utils.data.Dataset):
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
            self.questions[idx],          # dummy (raw text)
            self.question_token[idx],     # q
            self.question_mask[idx],      # a
            self.positive_masks[idx],     # positive
            self.q_embedding[idx],        # pre
            self.answer[idx]
        )
        

class dpr(nn.Module):
    def __init__(self,n_dim = 768):
        super().__init__()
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
        
    def forward(self,x):
        return self.output(x)
    
    def encode(self,pre):
        return self.question(pre)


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

data = torch.load(os.path.join(task_folder,'GraphText.pt'))
edges = data['edges']
final_embeddings = data['features']

train_dataset = torch.load(os.path.join(task_folder,'train_dataset.pt'),weights_only=False)
test_dataset = torch.load(os.path.join(task_folder,'test_dataset.pt'),weights_only=False)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size =32, shuffle=False)

device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
num_epochs = 300


final_embeddings = final_embeddings.to(device)
edges = edges.to(device)

model = dpr()

model.to(device)
model.train()

optimizer = torch.optim.Adam(model.parameters(), lr=1e-5,weight_decay=1e-4)
for epoch in range(num_epochs):
    epoch_loss = 0
    with tqdm(total=len(train_loader), desc=f"Epoch {epoch+1}/{num_epochs}") as pbar:
        for batch in train_loader:
            dummy,q,a,positive,pre, dd = batch
            positive = positive.to(device)
            pre = pre.to(device)
            optimizer.zero_grad()
            v = model(final_embeddings)
            pre = model.encode(pre)
            loss = dpr_loss(pre,v,positive)
            epoch_loss += loss.item()
            loss.backward()
            optimizer.step()
            pbar.set_postfix(loss=epoch_loss / (pbar.n + 1))
            pbar.update(1)
    if epoch % 100 == 0:
        torch.save(model.state_dict(), os.path.join(task_folder,'dpr_fine.pt'))
torch.save(model.state_dict(), os.path.join(task_folder,'dpr_fine.pt'))

n = len(final_embeddings)
vector_db = model(final_embeddings).to('cpu')
model = model.to('cpu')
kvals = [1,3,5,7,10]

for k in kvals:
    total_queries = 0
    correct_at_k = 0
    mrr_total = 0
    all_topk_preds = []  

    for batch in test_loader:
        dummy, q, a, pos_mask, query_embeds, dd = batch

        query_embeds = model.encode(query_embeds)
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
    save_path = f"dpr_{k}.pkl"
    with open(os.path.join(task_folder,save_path), "wb") as f:
        pickle.dump(all_topk_preds, f)