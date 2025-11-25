"""
Model evaluation script
"""
import torch
import argparse
import os
import json
from pathlib import Path

from src.data_loader import create_data_loaders
from src.model import create_model
from utils.utils import load_checkpoint, ModelEvaluator


def main():
    """Main evaluation function"""
    parser = argparse.ArgumentParser(description='Evaluate CRNN OCR model')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model checkpoint')
    parser.add_argument('--data_root', type=str, 
                       default="./Doctor's Handwritten Prescription BD dataset",
                       help='Path to dataset root directory')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for evaluation')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'],
                       help='Dataset split to evaluate on')
    parser.add_argument('--output_dir', type=str, default='./evaluation_results',
                       help='Directory to save evaluation results')
    parser.add_argument('--save_predictions', action='store_true',
                       help='Save predictions to file')
    parser.add_argument('--visualize', action='store_true',
                       help='Create visualization plots')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = load_checkpoint(args.model_path, device)
    
    config = checkpoint['config']
    vocab_size = checkpoint['vocab_size']
    
    model = create_model(
        vocab_size=vocab_size,
        input_channels=config['input_channels'],
        hidden_size=config['hidden_size']
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded model from {args.model_path}")
    print(f"Model vocabulary size: {vocab_size}")
    
    # Create data loaders
    train_loader, val_loader, test_loader, _, dataset = create_data_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=4
    )
    
    # Select dataloader based on split
    if args.split == 'train':
        dataloader = train_loader
        split_name = 'Training'
    elif args.split == 'val':
        dataloader = val_loader
        split_name = 'Validation'
    else:
        dataloader = test_loader
        split_name = 'Test'
    
    print(f"Evaluating on {split_name} set ({len(dataloader.dataset)} samples)")
    
    # Create evaluator
    evaluator = ModelEvaluator(model, dataset, device)
    
    # Run evaluation
    print("Running evaluation...")
    metrics, predictions, targets = evaluator.evaluate_on_dataloader(dataloader)
    
    # Print results
    print("\n" + "="*50)
    print(f"EVALUATION RESULTS - {split_name} Set")
    print("="*50)
    print(f"Average Loss: {metrics['avg_loss']:.4f}")
    print(f"Character Accuracy: {metrics['char_accuracy']:.4f}")
    print(f"Word Accuracy: {metrics['word_accuracy']:.4f}")
    print(f"BLEU Score: {metrics['bleu_score']:.4f}")
    print("="*50)
    
    # Save metrics to file
    metrics_file = os.path.join(args.output_dir, f'{args.split}_metrics.json')
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {metrics_file}")
    
    # Save predictions if requested
    if args.save_predictions:
        predictions_file = os.path.join(args.output_dir, f'{args.split}_predictions.json')
        results = {
            'predictions': predictions,
            'targets': targets,
            'metrics': metrics
        }
        with open(predictions_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"Predictions saved to {predictions_file}")
    
    # Create visualizations if requested
    if args.visualize:
        print("Creating visualizations...")
        
        # Plot sample predictions
        plot_path = os.path.join(args.output_dir, f'{args.split}_predictions_plot.png')
        evaluator.plot_predictions(predictions, targets, num_samples=10, save_path=plot_path)
        
        # Character distribution analysis
        char_dist_path = os.path.join(args.output_dir, f'{args.split}_char_distribution.png')
        evaluator.character_distribution_analysis(predictions, targets, save_path=char_dist_path)
        
        print(f"Visualizations saved to {args.output_dir}")
    
    # Show some example predictions
    print(f"\nSample predictions from {split_name} set:")
    print("-" * 80)
    for i in range(min(10, len(predictions))):
        print(f"Target:    {targets[i]}")
        print(f"Predicted: {predictions[i]}")
        
        # Calculate similarity
        import editdistance
        similarity = 1.0 - (editdistance.eval(predictions[i], targets[i]) / max(len(targets[i]), 1))
        print(f"Similarity: {similarity:.3f}")
        print("-" * 80)


if __name__ == '__main__':
    main()