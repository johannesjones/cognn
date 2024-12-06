"""
Node Classification Example

This example demonstrates how to use CoGNN for node classification tasks.
It uses the Cora dataset as an example and shows:
1. Basic model setup
2. Data loading and preprocessing
3. Training loop implementation
4. Evaluation metrics
5. Using different encoders

Usage:
    python -m cognn.examples.basic.node_classification [--hidden_dim DIM] [--num_layers N]

Options:
    --hidden_dim DIM    Hidden dimension size [default: 64]
    --num_layers N      Number of layers [default: 3]
    --dropout RATE      Dropout rate [default: 0.5]
    --lr RATE          Learning rate [default: 0.01]
    --epochs N         Number of epochs [default: 200]
    --encoder STR      Encoder type [default: lap_pe]
    --device STR       Device to use [default: cuda]
"""

import argparse
import torch
from models.cognn import CoGNN
from torch_geometric.datasets import Planetoid

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Node Classification Example')
    parser.add_argument('--hidden_dim', type=int, default=64,
                      help='Hidden dimension size')
    parser.add_argument('--num_layers', type=int, default=3,
                      help='Number of layers')
    parser.add_argument('--dropout', type=float, default=0.5,
                      help='Dropout rate')
    parser.add_argument('--lr', type=float, default=0.01,
                      help='Learning rate')
    parser.add_argument('--epochs', type=int, default=200,
                      help='Number of epochs')
    parser.add_argument('--encoder', type=str, default='lap_pe',
                      help='Encoder type')
    parser.add_argument('--device', type=str, default='cuda',
                      help='Device to use')
    return parser.parse_args()

def run_node_classification(args):
    """Run node classification example.
    
    Args:
        args: Command line arguments
        
    Returns:
        dict: Results containing training history and final metrics
    """
    # Load dataset
    dataset = Planetoid(root='/tmp/Cora', name='Cora')
    data = dataset[0].to(args.device)

    # Initialize model
    model = CoGNN(
        in_dim=dataset.num_features,
        out_dim=dataset.num_classes,
        gnn_type="gcn",
        encoder=args.encoder,
        config={
            "env_hidden_dim": args.hidden_dim,
            "env_layers": args.num_layers,
            "dropout": args.dropout
        }
    ).to(args.device)

    # Training setup
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss()
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_acc': [],
        'test_acc': []
    }

    def train_epoch():
        """Train for one epoch."""
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        return loss.item()

    def evaluate():
        """Evaluate model performance."""
        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index)
            pred = out.argmax(dim=-1)
            
            results = {}
            for split in ['train', 'val', 'test']:
                mask = getattr(data, f'{split}_mask')
                acc = pred[mask].eq(data.y[mask]).float().mean()
                results[f'{split}_acc'] = acc.item()
                
            return results

    # Training loop
    best_val_acc = 0
    best_test_acc = 0
    
    for epoch in range(args.epochs):
        # Training
        loss = train_epoch()
        history['train_loss'].append(loss)
        
        # Evaluation
        metrics = evaluate()
        for k, v in metrics.items():
            history[k].append(v)
            
        # Track best performance
        if metrics['val_acc'] > best_val_acc:
            best_val_acc = metrics['val_acc']
            best_test_acc = metrics['test_acc']
            
        # Logging
        if (epoch + 1) % 20 == 0:
            print(f'Epoch {epoch+1:03d}, Loss: {loss:.4f}, '
                  f'Train: {metrics["train_acc"]:.4f}, '
                  f'Val: {metrics["val_acc"]:.4f}, '
                  f'Test: {metrics["test_acc"]:.4f}')
    
    print(f'Best Test: {best_test_acc:.4f}')
    return history

if __name__ == '__main__':
    args = parse_args()
    history = run_node_classification(args)
    