import argparse
import os
import pickle

import torch
from torch.utils.data import DataLoader, Dataset

from graph_model import GNN_ENCODING_TYPE, GraphRAG


# Keep this name available for datasets pickled by dataset.py as __main__.
class RAGQADataset(Dataset):
    def __init__(self, questions, question_token, question_mask, positive_masks, q_embedding, answer):
        self.questions = questions
        self.question_token = question_token
        self.question_mask = question_mask
        self.positive_masks = positive_masks
        self.q_embedding = q_embedding
        self.answer = answer

    def __len__(self):
        return self.question_token.size(0)

    def __getitem__(self, idx):
        return (self.questions[idx], self.question_token[idx], self.question_mask[idx],
                self.positive_masks[idx], self.q_embedding[idx], self.answer[idx])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input', required=True, help='Input testing folder')
    parser.add_argument('--checkpoint', default='gnn.pt', help='Checkpoint filename or absolute path')
    parser.add_argument('-l', '--lap', '--pe-dim', dest='pe_dim', type=int,
                        help='Encoding dimension; defaults to the saved training value')
    parser.add_argument('--gnn-hidden', type=int, help='Must match the saved GNN hidden dimension')
    parser.add_argument('--gnn-layers', type=int, help='Must match the saved GNN layer count')
    parser.add_argument('--gnn-dropout', type=float, help='Must match the saved GNN dropout')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Evaluation device, such as cpu, cuda, or cuda:0')
    parser.add_argument('-b', '--batch', type=int, default=16, help='Batch size')
    parser.add_argument('-a', '--alpha', type=float, help='Must match the saved S3PE coefficient')
    parser.add_argument('-d', '--hidden', type=int, help='Must match the saved retrieval hidden dimension')
    parser.add_argument('-q', '--question', action=argparse.BooleanOptionalAction, default=None,
                        help='Question encoding; defaults to the saved training value')
    args = parser.parse_args()
    if args.batch < 1:
        parser.error('Batch size must be positive')

    checkpoint = torch.load(
        os.path.join(args.input, args.checkpoint), map_location='cpu', weights_only=True
    )
    if checkpoint.get('encoding_type') != GNN_ENCODING_TYPE:
        parser.error('This checkpoint is not a learned GraphSAGE model. '
                     'Retrain the model with train_model.py before evaluation.')
    model_config = checkpoint['model_config']
    for argument, key in (('pe_dim', 'n_pe'), ('gnn_hidden', 'gnn_hidden'),
                          ('gnn_layers', 'gnn_layers'), ('gnn_dropout', 'gnn_dropout'),
                          ('alpha', 'alpha'), ('hidden', 'hidden1')):
        value = getattr(args, argument)
        if value is not None and value != model_config[key]:
            parser.error(f"--{argument.replace('_', '-')} must match the saved training value "
                         f"({model_config[key]})")
    question_encoding = checkpoint['question_encoding']
    if args.question is not None and args.question != question_encoding:
        parser.error('--question must match the saved training value')

    device = torch.device(args.device)
    data = torch.load(os.path.join(args.input, 'GraphText.pt'), map_location='cpu', weights_only=True)
    features = data['features'].to(device=device, dtype=torch.float32)
    if features.ndim != 2 or features.shape[0] == 0:
        parser.error('GraphText.pt must contain a non-empty node feature matrix')
    if features.shape[1] != model_config['n_dim']:
        parser.error('Node feature dimension must match the saved training value')
    test_dataset = torch.load(
        os.path.join(args.input, 'test_dataset.pt'), weights_only=False, map_location='cpu'
    )
    if not len(test_dataset):
        parser.error('The test dataset must contain at least one query')
    test_loader = DataLoader(test_dataset, batch_size=args.batch, shuffle=False)
    model = GraphRAG(features.shape[0], data['edges'], **model_config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    with torch.inference_mode():
        vector_db = model(features).cpu()
        for k in (1, 3, 5, 7, 10):
            effective_k = min(k, features.shape[0])
            total_queries = 0
            correct_at_k = 0
            mrr_total = 0
            all_topk_preds = []
            for batch in test_loader:
                _, _, _, positive_mask, query_features, _ = batch
                query_features = query_features.float()
                if question_encoding:
                    query_features = model.encode(query_features.to(device)).cpu()
                scores = query_features @ vector_db.T
                topk_indices = torch.topk(scores, k=effective_k, dim=1).indices
                relevant = torch.gather(positive_mask, 1, topk_indices)
                correct_at_k += relevant.any(dim=1).float().sum().item()
                ranks = torch.arange(1, effective_k + 1).expand_as(relevant)
                reciprocal_ranks = (relevant * (1.0 / ranks)).max(dim=1).values
                mrr_total += reciprocal_ranks.sum().item()
                total_queries += query_features.size(0)
                all_topk_preds.extend(topk_indices.tolist())
            print(f'Recall@{k}: {correct_at_k / total_queries:.4f}')
            print(f'MRR@{k}: {mrr_total / total_queries:.4f}')
            with open(os.path.join(args.input, f's3_{k}.pkl'), 'wb') as handle:
                pickle.dump(all_topk_preds, handle)


if __name__ == '__main__':
    main()
