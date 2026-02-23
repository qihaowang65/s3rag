import torch
import torch.nn.functional as F
import os
import numpy as np 
import sys
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
import pickle

folder = sys.argv[1]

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


data = torch.load(os.path.join(folder,'GraphText.pt'))
edges = data['edges']
final_embeddings = data['features']

test_dataset = torch.load(os.path.join(folder,'/test_dataset.pt'),weights_only=False)

test_loader  = DataLoader(test_dataset, batch_size =16, shuffle=False)

n = len(final_embeddings)
vector_db = final_embeddings
kvals = [1,3,5,7,10]

for k in kvals:
    total_queries = 0
    correct_at_k = 0
    mrr_total = 0
    all_topk_preds = []  

    for batch in test_loader:
        dummy, q, a, pos_mask, query_embeds, dd = batch

        query_embeds = F.normalize(query_embeds, dim=1)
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
    with open(os.path.join(folder,save_path), "wb") as f:
        pickle.dump(all_topk_preds, f)