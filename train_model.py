import argparse
import os

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from graph_model import GNN_ENCODING_TYPE, GraphRAG, dpr_loss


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
    parser.add_argument('-i', '--input', required=True, help='Input training folder')
    parser.add_argument('-l', '--lap', '--pe-dim', dest='pe_dim', type=int, default=64,
                        help='Learned GNN encoding dimension (default: 64)')
    parser.add_argument('--gnn-hidden', type=int, default=128, help='GNN hidden dimension')
    parser.add_argument('--gnn-layers', type=int, default=2, help='Number of GraphSAGE layers')
    parser.add_argument('--gnn-dropout', type=float, default=0.1, help='GNN dropout probability')
    parser.add_argument('--seed', type=int, default=42, help='Model and data shuffle seed')
    parser.add_argument('--learning-rate', type=float, default=1e-5, help='Joint optimizer learning rate')
    parser.add_argument('--checkpoint', default='gnn.pt', help='Checkpoint filename or absolute path')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Training device, such as cpu, cuda, or cuda:0')
    parser.add_argument('-b', '--batch', type=int, default=16, help='Batch size')
    parser.add_argument('-e', '--epoch', type=int, default=500, help='Number of training epochs')
    parser.add_argument('-a', '--alpha', type=float, default=1, help='Coefficient for S3PE')
    parser.add_argument('-d', '--hidden', type=int, default=768, help='Retrieval hidden dimension')
    parser.add_argument('-q', '--question', action='store_true', help='Train the question encoder')
    args = parser.parse_args()
    if min(args.pe_dim, args.gnn_layers, args.hidden, args.batch, args.epoch) < 1:
        parser.error('Dimensions, layer count, batch size, and epoch count must be positive')
    if args.gnn_hidden < 2 or not 0 <= args.gnn_dropout < 1 or args.learning_rate <= 0:
        parser.error('Require gnn-hidden >= 2, 0 <= gnn-dropout < 1, and learning-rate > 0')

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    data = torch.load(os.path.join(args.input, 'GraphText.pt'), map_location='cpu', weights_only=True)
    features = data['features'].to(device=device, dtype=torch.float32)
    if features.ndim != 2 or features.shape[0] == 0:
        parser.error('GraphText.pt must contain a non-empty node feature matrix')
    train_dataset = torch.load(
        os.path.join(args.input, 'train_dataset.pt'), weights_only=False, map_location='cpu'
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch, shuffle=True)
    model_config = {
        'n_dim': features.shape[1], 'n_pe': args.pe_dim, 'hidden1': args.hidden,
        'alpha': args.alpha, 'gnn_hidden': args.gnn_hidden,
        'gnn_layers': args.gnn_layers, 'gnn_dropout': args.gnn_dropout,
    }
    model = GraphRAG(features.shape[0], data['edges'], **model_config).to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    checkpoint_path = os.path.join(args.input, args.checkpoint)

    def save_checkpoint():
        torch.save({
            'encoding_type': GNN_ENCODING_TYPE,
            'model_config': model_config,
            'question_encoding': args.question,
            'training_config': {'seed': args.seed, 'learning_rate': args.learning_rate},
            'model_state_dict': model.state_dict(),
        }, checkpoint_path)

    for epoch in range(args.epoch):
        epoch_loss = 0
        with tqdm(train_loader, desc=f'Epoch {epoch + 1}/{args.epoch}') as batches:
            for batch_index, batch in enumerate(batches):
                _, _, _, positive, question_features, _ = batch
                positive = positive.to(device)
                question_features = question_features.to(device=device, dtype=torch.float32)
                optimizer.zero_grad()
                # Recompute learned encodings on every step to keep the gradient path.
                passages = model(features)
                if args.question:
                    question_features = model.encode(question_features)
                loss = dpr_loss(question_features, passages, positive)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                batches.set_postfix(loss=epoch_loss / (batch_index + 1))
        if (epoch + 1) % 100 == 0:
            save_checkpoint()
    save_checkpoint()
    print(f'Saved GNN model to {checkpoint_path}')


if __name__ == '__main__':
    main()
