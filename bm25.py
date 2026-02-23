from rank_bm25 import BM25Okapi
from nltk.tokenize import word_tokenize
import numpy as np
import pickle
from torch.utils.data import DataLoader, Dataset
import torch
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument('-t','--text', type = str, help = 'Context File', required=True)
parser.add_argument('-i','--input', type =str, help='Input Folder', required=True)
args = vars(parser.parse_args())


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



context_file = args['text']
input_folder = args['input']
test_dataset = torch.load(os.path.join(input_folder,'test_dataset.pt'),weights_only=False)
with open(context_file,'r+') as fp:
    lines = fp.readlines()
gt = []

all_questions = []
for each in test_dataset:
    all_questions.append(each[0])
    gt.append(torch.nonzero(each[3], as_tuple=True)[0].tolist())

kvals = [1, 3, 5, 7, 10]
tokenized_corpus = [doc.split() for doc in lines]
bm25 = BM25Okapi(tokenized_corpus)

Q = len(all_questions)


for k in kvals:
    correct_at_k = 0
    mrr_total = 0

    all_topk_preds = []   

    for qid, question in enumerate(all_questions):
        query_tokens = question.split()
        scores = bm25.get_scores(query_tokens) 
        topk_indices = np.argsort(scores)[::-1][:k]
        all_topk_preds.append(topk_indices.tolist())


        gt_set = set(gt[qid])


        hit = any(idx in gt_set for idx in topk_indices)
        correct_at_k += int(hit)


        rr = 0.0
        for rank, idx in enumerate(topk_indices, start=1):
            if idx in gt_set:
                rr = 1.0 / rank
                break
        mrr_total += rr

    recall_at_k = correct_at_k / Q
    mrr_at_k = mrr_total / Q

    print(f"Recall@{k}: {recall_at_k:.4f}")
    print(f"MRR@{k}: {mrr_at_k:.4f}")

    save_path = f"bm_{k}.pkl"
    with open(os.path.join(input_folder,save_path), "wb") as f:
        pickle.dump(all_topk_preds, f)