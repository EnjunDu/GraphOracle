# multi_dataset_train.py

import os
from copy import deepcopy
from tempfile import TemporaryDirectory
import argparse
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np
import logging
from load_data import DataLoader
from base_model import BaseModel
from models import RED_GNN_induc
from tqdm import tqdm



def main():
    parser = argparse.ArgumentParser(description="Multi-dataset training and inference for GraphOracle")
    
    # Mode selection
    parser.add_argument('--mode', type=str, required=True, choices=['train', 'zero-shot', 'finetune'], 
                       help="Operation mode: train, zero-shot, or finetune")
    
    # Dataset arguments
    parser.add_argument('--datasets', nargs='+', required=True, 
                       help="Paths to datasets (without _ind suffix)")
    
    # Model arguments
    parser.add_argument('--model_path', type=str, 
                       help="Path to pre-trained model for inference modes")
    parser.add_argument('--num_layers', type=int, default=None,
                       help="Number of layers in relation encoder")
    
    # Training settings
    parser.add_argument('--seed', type=int, default=42, 
                       help="Random seed")
    parser.add_argument('--num_gpus', type=int, default=1, 
                       help="Number of GPUs to use")
    parser.add_argument('--gpu', type=int, default=0, 
                       help="GPU ID for single-GPU operations")
    parser.add_argument('--gpu_ids', nargs='+', type=int,
                       help="Specific GPU IDs to use for multi-GPU training")
    parser.add_argument('--max_epochs', type=int, default=200, 
                       help="Maximum number of epochs")
    parser.add_argument('--early_stopping', type=int, default=10, 
                       help="Number of epochs without improvement before early stopping")
    parser.add_argument('--finetune_epochs', type=int, default=50, 
                       help="Number of epochs for fine-tuning")
    
    # Model saving
    parser.add_argument('--save_model', action='store_true', 
                       help="Save model after training each dataset")
    parser.add_argument('--model_dir', type=str, default='saved_models', 
                       help="Directory to save trained models")
    parser.add_argument('--keep_history', action='store_true',
                       help="Keep separate model files for each dataset in addition to the latest model")
    
    # Data loading options
    parser.add_argument('--rel_single', action='store_true', 
                       help="Use single relations instead of bidirectional")
    parser.add_argument('--rel_reverse_only', action='store_true', 
                       help="Use reverse relations only")
    parser.add_argument('--fact_ratio', type=float,
                       help="Ratio of facts to training triples")
    parser.add_argument('--remove_1hop_edges', action='store_true', 
                       help="Remove 1-hop edges to prevent leakage")
    
    # Logging
    parser.add_argument('--log_file', type=str, default='red_gnn.log', 
                       help="Log file path")
    parser.add_argument('--num_heads', type=int, default=8, 
                       help="Number of attention heads")
    
    parser.add_argument('--num_negatives', type=int,
                        help='Negatives per positive, 0 for full softmax. Defaults to full up to 8192 entities, 64 above.')
    parser.add_argument('--rank_weight', type=float, default=0.,
                        help='Weight of the smooth reciprocal rank objective')
    parser.add_argument('--hard_negatives', type=int,
                        help='Number of highest scoring negatives for the auxiliary pairwise loss')
    parser.add_argument('--batch_size', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--validation_only', action='store_true')
    parser.add_argument('--rule_weight', type=float, default=0.,
                        help='Add log path evidence to scores during validation and inference')
    parser.add_argument('--fit_rules', action='store_true',
                        help='Use support-only path evidence in the training objective too')
    parser.add_argument('--rule_hops', type=int, choices=[1, 2, 3], default=3)
    parser.add_argument('--retain_paths', action='store_true',
                        help='Prioritize a random spanning forest when sampling training support')
    parser.add_argument('--retain_entities', action='store_true',
                        help='Prioritize the first incident edge of each entity when building training support')
    parser.add_argument('--neighbor_context', action='store_true')
    parser.add_argument('--nonbacktracking', action='store_true')
    parser.add_argument('--cardinality', action='store_true')
    parser.add_argument('--walk_context', action='store_true')
    parser.add_argument('--pair_context', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--gated', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--target_dropout', action='store_true',
                        help='Use the target dataset dropout during fine-tuning')
    parser.add_argument('--reinitialize', action='store_true',
                        help='Run the fine-tuning schedule from random weights with the checkpoint architecture')
    parser.add_argument('--ensemble_paths', nargs='+', default=[],
                        help='Additional checkpoints to average with model_path for inference')
    parser.add_argument('--entity_context', action=argparse.BooleanOptionalAction, default=None,
                        help='Condition entity updates on incoming relation profiles')
    parser.add_argument('--context_updates', action=argparse.BooleanOptionalAction, default=None,
                        help='Also use entity context in each message passing layer')
    parser.add_argument('--test_with_valid', action='store_true',
                        help='Include validation triples in the test support graph only')
    args = parser.parse_args()
    if (args.reinitialize or args.target_dropout) and args.mode != 'finetune':
        parser.error('--reinitialize and --target_dropout require --mode finetune')
    if args.ensemble_paths and args.mode != 'zero-shot':
        parser.error('--ensemble_paths requires --mode zero-shot')
    if (args.num_negatives is not None and args.num_negatives < 0) or min(args.num_heads, args.max_epochs, args.finetune_epochs) < 1:
        parser.error('Invalid training parameters')
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    if min(args.num_gpus, args.early_stopping) < 1 or (args.num_layers is not None and args.num_layers < 1):
        parser.error('Expected positive counts for GPUs, layers and patience')
    if args.batch_size is not None and args.batch_size < 1:
        parser.error('Expected a positive batch size')
    if not 0 <= args.rank_weight < float('inf'):
        parser.error('Invalid rank weight')
    if args.hard_negatives is not None and args.hard_negatives < 0:
        parser.error('Expected a non-negative hard negative count')
    if args.fit_rules and (not args.rule_weight or args.mode == 'zero-shot'):
        parser.error('--fit_rules requires training and a positive --rule_weight')
    if not np.isfinite(args.rule_weight) or args.rule_weight < 0:
        parser.error('Expected a non-negative rule weight')
    if args.lr is not None and args.lr <= 0:
        parser.error('Expected a positive learning rate')
    # Input validation
    if args.num_gpus > 1 and args.gpu_ids and len(args.gpu_ids) != args.num_gpus:
        parser.error(f"When specifying gpu_ids, please provide exactly {args.num_gpus} GPU IDs")
    
    # Setup logging
    setup_logging(args)
    logging.info(f"Seed {args.seed}, validation edges in test graph: {args.test_with_valid}")
    
    # Run the requested mode
    if args.mode == 'train':
        multi_dataset_train(args)
    elif args.mode == 'zero-shot':
        if not args.model_path:
            logging.error("--model_path is required for zero-shot mode")
            return
        zero_shot_inference(args)
    elif args.mode == 'finetune':
        if not args.model_path:
            logging.error("--model_path is required for finetune mode")
            return
        if args.save_model and os.path.realpath(args.model_path) == os.path.realpath(os.path.join(args.model_dir, 'latest_model.pt')):
            parser.error('Choose a separate --model_dir to preserve the pretrained checkpoint')
        finetune_inference(args)


def setup_logging(args):
    """Configure logging"""
    logging.basicConfig(
        filename=args.log_file,
        format='%(asctime)s - %(levelname)s - %(message)s',
        level=logging.INFO
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    logging.getLogger('').addHandler(console)


def setup(rank, world_size, gpu_ids):
    """
    Setup distributed training environment using specific GPU IDs
    """
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    
    # Set the device ID based on the provided GPU IDs
    if gpu_ids and rank < len(gpu_ids):
        # Use the specific GPU ID for this rank
        gpu_id = gpu_ids[rank]
        torch.cuda.set_device(gpu_id)
    else:
        # Fallback to using consecutive GPUs
        torch.cuda.set_device(rank)
    
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def cleanup():
    """Clean up distributed process group"""
    dist.destroy_process_group()


def save_model(model, optimizer, scheduler, epoch, dataset_name, args):
    """Save model checkpoint"""
    if not os.path.exists(args.model_dir):
        os.makedirs(args.model_dir)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'epoch': epoch,
        'architecture': model.architecture,
        'seed': args.seed,
        'fact_ratio': model.loader.fact_ratio,
        'num_negatives': model.num_negatives,
        'last_dataset': dataset_name,  # Store the last dataset it was trained on
    }
    
    # Use a fixed filename - always save to the same file
    save_path = os.path.join(args.model_dir, "latest_model.pt")
    if getattr(args, 'pretraining', None):
        checkpoint['pretraining'] = args.pretraining
    temporary = save_path + '.tmp'
    torch.save(checkpoint, temporary)
    os.replace(temporary, save_path)
    
    # Optionally keep a history file if you want to preserve each version
    if args.keep_history:
        history_path = os.path.join(args.model_dir, f"model_{dataset_name}.pt")
        torch.save(checkpoint, history_path)
        logging.info(f"Model saved to {save_path} and history copy to {history_path}")
    else:
        logging.info(f"Model saved to {save_path} (overwriting previous version)")


def load_model(model, optimizer, scheduler, checkpoint_path, device):
    """Load model from checkpoint with security considerations"""
    if os.path.exists(checkpoint_path):
        # Use weights_only=True for better security
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        if optimizer:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint.get('epoch', 0)  # Use get with default to be more robust
        logging.info(f"Loaded model from {checkpoint_path}")
        return start_epoch + 1
    return 0


def get_dataset_hyperparams(dataset_name):
    """Get dataset-specific hyperparameters"""
    dataset_name = dataset_name.removesuffix('_ind')
    opts = argparse.Namespace()
    
    # Dataset-specific hyperparameters
    opts.gated = dataset_name in {'fb237_v1', 'fb237_v2', 'nell_v1'}
    opts.pair_context = opts.gated
    opts.entity_context = False
    opts.context_updates = False
    opts.fact_ratio = 0.9
    opts.hard_negatives = 0
    if dataset_name == 'WN18RR_v1':
        opts.fact_ratio = 0.8
        opts.lr = 0.002
        opts.lamb = 0.0002
        opts.decay_rate = 0.991
        opts.hidden_dim = 64
        opts.attn_dim = 5
        opts.dropout = 0.21
        opts.act = 'idd'
        opts.n_layer = 5
        opts.n_batch = 16
    elif dataset_name == 'fb237_v1':
        opts.lr = 0.003
        opts.entity_context = True
        opts.context_updates = True
        opts.lamb = 0.0003
        opts.decay_rate = 0.994
        opts.hidden_dim = 32
        opts.attn_dim = 5
        opts.dropout = 0.23
        opts.act = 'relu'
        opts.n_layer = 3
        opts.n_batch = 20
    elif dataset_name == 'nell_v1':
        opts.hard_negatives = 16
        opts.lr = 0.0021
        opts.lamb = 0.000189
        opts.decay_rate = 0.9937
        opts.hidden_dim = 48
        opts.attn_dim = 5
        opts.dropout = 0.2460
        opts.act = 'relu'
        opts.n_layer = 5
        opts.n_batch = 10
    elif dataset_name == 'WN18RR_v2':
        opts.lr = 0.0016
        opts.lamb = 0.0004
        opts.decay_rate = 0.994
        opts.hidden_dim = 48
        opts.attn_dim = 3
        opts.dropout = 0.02
        opts.act = 'relu'
        opts.n_layer = 5
        opts.n_batch = 20
    elif dataset_name == 'fb237_v2':
        opts.lr = 0.002
        opts.entity_context = True
        opts.context_updates = True
        opts.lamb = 0.0002
        opts.decay_rate = 0.993
        opts.hidden_dim = 48
        opts.attn_dim = 5
        opts.dropout = 0.3
        opts.act = 'relu'
        opts.n_layer = 3
        opts.n_batch = 20
    elif dataset_name == 'nell_v2':
        opts.lr = 0.0075
        opts.lamb = 0.000066
        opts.decay_rate = 0.9996
        opts.hidden_dim = 48
        opts.attn_dim = 5
        opts.dropout = 0.2881
        opts.act = 'relu'
        opts.n_layer = 3
        opts.n_batch = 100
    elif dataset_name == 'WN18RR_v3':
        opts.lr = 0.0014
        opts.lamb = 0.000034
        opts.decay_rate = 0.991
        opts.hidden_dim = 64
        opts.attn_dim = 5
        opts.dropout = 0.28
        opts.act = 'tanh'
        opts.n_layer = 5
        opts.n_batch = 64
        opts.entity_context = True
        opts.context_updates = True
    elif dataset_name == 'fb237_v3':
        opts.lr = 0.0006
        opts.lamb = 0.000023
        opts.decay_rate = 0.994
        opts.hidden_dim = 48
        opts.attn_dim = 3
        opts.dropout = 0.27
        opts.act = 'relu'
        opts.n_layer = 3
        opts.n_batch = 20
    elif dataset_name == 'nell_v3':
        opts.lr = 0.0008
        opts.lamb = 0.0004
        opts.decay_rate = 0.995
        opts.hidden_dim = 16
        opts.attn_dim = 3
        opts.dropout = 0.06
        opts.act = 'relu'
        opts.n_layer = 3
        opts.n_batch = 10
    elif dataset_name == 'WN18RR_v4':
        opts.lr = 0.006
        opts.lamb = 0.000132
        opts.decay_rate = 0.991
        opts.hidden_dim = 32
        opts.attn_dim = 5
        opts.dropout = 0.11
        opts.act = 'relu'
        opts.n_layer = 5
        opts.n_batch = 64
    elif dataset_name == 'fb237_v4':
        opts.lr = 0.0052
        opts.lamb = 0.000018
        opts.decay_rate = 0.999
        opts.hidden_dim = 48
        opts.attn_dim = 5
        opts.dropout = 0.07
        opts.act = 'idd'
        opts.n_layer = 5
        opts.n_batch = 20
    elif dataset_name == 'nell_v4':
        opts.lr = 0.0005
        opts.lamb = 0.000398
        opts.decay_rate = 1
        opts.hidden_dim = 16
        opts.attn_dim = 5
        opts.dropout = 0.1472
        opts.act = 'tanh'
        opts.n_layer = 5
        opts.n_batch = 20
    else:
        # Default hyperparameters
        opts.lr = 0.00016
        opts.lamb = 0.0004
        opts.decay_rate = 0.994
        opts.hidden_dim = 48
        opts.attn_dim = 3
        opts.dropout = 0.02
        opts.act = 'relu'
        opts.n_layer = 5
        opts.n_batch = 10
    
    settings = {
        'WN18RR': (0.003, 'idd', 5, 3, 64, 50),
        'fb15k-237': (0.0009, 'relu', 4, 4, 48, 10),
        'nell': (0.0011, 'relu', 5, 4, 48, 5),
        'YAGO': (0.001, 'relu', 7, 4, 64, 5),
        'NL-100': (0.0016, 'relu', 5, 3, 48, 10),
        'NL-75': (0.0013, 'relu', 5, 3, 48, 10),
        'NL-50': (0.0015, 'tanh', 5, 3, 48, 10),
        'NL-25': (0.0016, 'relu', 5, 3, 48, 10),
        'WK-100': (0.0027, 'relu', 5, 3, 48, 10),
        'WK-75': (0.0018, 'relu', 5, 3, 48, 10),
        'WK-50': (0.0022, 'relu', 5, 3, 48, 10),
        'WK-25': (0.0023, 'idd', 5, 3, 48, 10),
        'FB-100': (0.0043, 'relu', 5, 3, 48, 10),
        'FB-75': (0.0037, 'relu', 5, 3, 48, 10),
        'FB-50': (0.0008, 'relu', 5, 3, 48, 10),
        'FB-25': (0.0005, 'tanh', 5, 3, 16, 24),
    }
    opts.num_layers = 4 if dataset_name in {'WN18RR_v2', 'WN18RR_v3', 'fb237_v4', 'nell_v4'} else 3
    if dataset_name in settings:
        opts.lr, opts.act, opts.n_layer, opts.num_layers, opts.hidden_dim, opts.n_batch = settings[dataset_name]
    if dataset_name == 'fb237_v1':
        opts.n_layer = 5
    return opts


def create_loader(args, dataset_path, dataset_name):
    ratio = args.fact_ratio
    if ratio is None:
        ratio = get_dataset_hyperparams(dataset_name).fact_ratio
    return DataLoader(dataset_path, args.rel_single, args.rel_reverse_only, ratio,
                      args.remove_1hop_edges, test_with_valid=args.test_with_valid, retain_entities=args.retain_entities,
                      retain_paths=args.retain_paths)


def configure(args, loader, dataset_name, architecture=None):
    opts = get_dataset_hyperparams(dataset_name)
    opts.n_ent = loader.n_ent
    opts.n_rel = loader.n_rel
    opts.num_layers = args.num_layers or opts.num_layers
    opts.num_heads = args.num_heads
    opts.n_batch = args.batch_size or opts.n_batch
    opts.lr = args.lr or opts.lr
    if getattr(args, 'entity_context', None) is not None:
        opts.entity_context = args.entity_context
    if getattr(args, 'context_updates', None) is not None:
        opts.context_updates = args.context_updates
    if getattr(args, 'hard_negatives', None) is not None:
        opts.hard_negatives = args.hard_negatives
    opts.rank_weight = getattr(args, 'rank_weight', 0.)
    opts.num_negatives = args.num_negatives
    if opts.num_negatives is None:
        opts.num_negatives = 0 if len(loader.train_entities) <= 8192 else 64
    for name in ('gated', 'pair_context', 'walk_context'):
        if getattr(args, name, None) is not None:
            setattr(opts, name, getattr(args, name))
    opts.nonbacktracking = getattr(args, 'nonbacktracking', False)
    if opts.nonbacktracking:
        opts.walk_context = True
    opts.cardinality = getattr(args, 'cardinality', False)
    opts.neighbor_context = getattr(args, 'neighbor_context', False)
    if opts.cardinality or opts.neighbor_context:
        opts.pair_context = True
    opts.fit_rules = getattr(args, 'fit_rules', False)
    opts.rule_weight = getattr(args, 'rule_weight', 0.)
    opts.rule_hops = getattr(args, 'rule_hops', 3)
    opts.seed = args.seed
    opts.fact_ratio = loader.fact_ratio
    if architecture:
        opts.entity_context = architecture.get('entity_context', False)
        opts.context_updates = architecture.get('context_updates', False)
        target_dropout = opts.dropout
        vars(opts).update(architecture)
        if getattr(args, 'target_dropout', False):
            opts.dropout = target_dropout
    return opts


def checkpoint_architecture(checkpoint):
    architecture = checkpoint.get('architecture', {}).copy()
    keys = checkpoint['model_state_dict']
    architecture.setdefault('entity_context', 'role_projection.0.weight' in keys)
    architecture.setdefault('context_updates', 'endpoint.weight' in keys)
    architecture.setdefault('gated', 'gnn_layers.0.modulation.weight' in keys)
    architecture.setdefault('pair_context', 'pair_scorer.start.weight' in keys)
    architecture.setdefault('neighbor_context', 'pair_scorer.neighbor.0.weight' in keys)
    architecture.setdefault('cardinality', 'pair_scorer.start.weight' in keys and keys['pair_scorer.start.weight'].size(1) in (21, 33))
    architecture.setdefault('nonbacktracking', 'walk_scorer.encoder.0.weight' in keys and keys['walk_scorer.encoder.0.weight'].size(1) == 21)
    architecture.setdefault('walk_context', 'walk_scorer.encoder.0.weight' in keys)
    return architecture


def transfer_compatible_params(target_model, source_state_dict, rank=0):
    """
    Transfer parameters that have compatible shapes from source to target model
    """
    # Get current parameters
    target_state_dict = target_model.state_dict()
    
    # Track statistics for logging
    total_params = len(target_state_dict)
    transferred = 0
    
    # Find compatible parameters
    compatible_params = {}
    for name, param in target_state_dict.items():
        if name in source_state_dict and param.shape == source_state_dict[name].shape:
            compatible_params[name] = source_state_dict[name]
            transferred += 1
    
    # Update model with compatible parameters
    target_state_dict.update(compatible_params)
    target_model.load_state_dict(target_state_dict)
    
    # Log transfer statistics
    if rank == 0:
        logging.info(f"Transferred {transferred}/{total_params} parameters from previous model")
        if transferred < total_params:
            logging.info(f"Model architectures differ - transferred only compatible parameters")
    
    return transferred > 0


def train_model(rank, world_size, args, dataset_path, previous_model_state=None):
    """Train model on a specific dataset with DDP support"""
    # Setup process group if using multiple GPUs
    if world_size > 1:
        setup(rank, world_size, args.gpu_ids)
    
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    # Extract dataset name
    dataset_parts = dataset_path.split('/')
    dataset_name = dataset_parts[-1] if dataset_parts[-1] else dataset_parts[-2]
    
    # Set device for this process - use specific GPU if provided
    if world_size > 1 and args.gpu_ids and rank < len(args.gpu_ids):
        device = torch.device(f"cuda:{args.gpu_ids[rank]}")
    else:
        gpu = rank if world_size > 1 else args.gpu
        device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    
    # Create results directory
    results_dir = 'results'
    if rank == 0 and not os.path.exists(results_dir):
        os.makedirs(results_dir)
    
    # Initialize data loader
    loader = create_loader(args, dataset_path, dataset_name)
    
    # Get hyperparameters for this dataset
    opts = configure(args, loader, dataset_name, getattr(args, 'shared_architecture', None))
    opts.perf_file = os.path.join(results_dir, f"{dataset_name}_perf.txt")
    
    # Initialize the model
    base_model = BaseModel(opts, loader, device)
    
    # Load previous model state if provided
    if previous_model_state is not None:
        # Transfer compatible parameters
        if rank == 0:
            logging.info(f"Attempting to transfer compatible parameters from previous model")
        
        transfer_compatible_params(base_model.model, previous_model_state, rank)
    
    # Wrap model with DDP if using multiple GPUs
    if world_size > 1:
        model = DDP(base_model.model, device_ids=[args.gpu_ids[rank]] if args.gpu_ids and rank < len(args.gpu_ids) else None)
    else:
        model = base_model.model
    
    # Print configuration (only from rank 0)
    if rank == 0:
        config_str = (f'Dataset: {dataset_name}, LR: {opts.lr:.6f}, Decay: {opts.decay_rate:.6f}, '
                    f'Lambda: {opts.lamb:.6f}, Hidden: {opts.hidden_dim}, Attn: {opts.attn_dim}, '
                    f'Layers: {opts.n_layer}, Batch: {opts.n_batch}, Dropout: {opts.dropout:.4f}, '
                    f'Act: {opts.act}, Fact ratio: {loader.fact_ratio:.2f}, Negatives: {opts.num_negatives}')
        logging.info(config_str)
        
        if world_size > 1:
            gpu_str = f"Using GPUs: {args.gpu_ids if args.gpu_ids else list(range(world_size))}"
            logging.info(gpu_str)
    
    # Create progress bar for epochs (only on rank 0)
    if rank == 0:
        epoch_pbar = tqdm(total=args.max_epochs, desc=f"Training on {dataset_name}", 
                         position=0, leave=True, dynamic_ncols=True, disable=None)
    
    # Training loop with early stopping
    best_mrr = -1
    best_epoch = 0
    best_str = ""
    early_stop_counter = 0
    
    for epoch in range(args.max_epochs):
        # Train for one epoch - FIXED: removed the rank parameter
        v_mrr, out_str = base_model.train_batch(model if world_size > 1 else None)
        if world_size > 1:
            metric = torch.tensor(v_mrr, device=device)
            dist.broadcast(metric, src=0)
            v_mrr = metric.item()
        
        # Shuffle training data after each epoch
        loader.shuffle_train()
        
        # Log performance (only from rank 0)
        if rank == 0:
            with open(opts.perf_file, 'a+') as f:
                f.write(f"Epoch {epoch}: {out_str}")
        
        # Check for improvement and handle early stopping
        if v_mrr > best_mrr:
            best_mrr = v_mrr
            best_str = out_str
            best_epoch = epoch
            best_state = deepcopy(base_model.model.state_dict())
            early_stop_counter = 0
            
            # Save best model (only from rank 0)
            if rank == 0 and args.save_model:
                save_model(base_model.model, base_model.optimizer, 
                          base_model.scheduler, epoch, dataset_name, args)
            
            if rank == 0:
                logging.info(f"Epoch {epoch}: New best performance - {best_str.strip()}")
        else:
            early_stop_counter += 1
            if rank == 0:
                logging.info(f"Epoch {epoch}: No improvement, counter: {early_stop_counter}/{args.early_stopping}")
        
        # Update progress bar (only on rank 0)
        if rank == 0:
            epoch_pbar.update(1)
            epoch_pbar.set_postfix({
                'MRR': f"{v_mrr:.4f}",
                'best_MRR': f"{best_mrr:.4f}",
                'counter': f"{early_stop_counter}/{args.early_stopping}"
            })
        
        # Synchronize early stopping across processes
        if world_size > 1:
            early_stop_tensor = torch.tensor([early_stop_counter], device=device)
            dist.all_reduce(early_stop_tensor, op=dist.ReduceOp.MAX)
            early_stop_counter = early_stop_tensor.item()
        
        if early_stop_counter >= args.early_stopping:
            if rank == 0:
                logging.info(f"Early stopping triggered after {epoch} epochs")
            break
    
    # Close progress bar
    if rank == 0:
        epoch_pbar.close()
        base_model.model.load_state_dict(best_state)
        if not args.validation_only:
            _, _, best_str = base_model.evaluate()
        logging.info(f"Best performance on {dataset_name} (epoch {best_epoch}): {best_str.strip()}")
    
    # Get best model state dict for next dataset
    best_model_state = None
    if args.save_model:
        checkpoint_path = os.path.join(args.model_dir, "latest_model.pt")
        if os.path.exists(checkpoint_path):
            # Use weights_only=True for security
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
            best_model_state = checkpoint['model_state_dict']
    else:
        # If not saving, use the current model state
        best_model_state = best_state
    
    if rank == 0 and getattr(args, 'transfer_path', None):
        torch.save(best_state, args.transfer_path)

    # Clean up process group
    if world_size > 1:
        cleanup()
    
    return best_model_state


def multi_dataset_train(args):
    """Train model sequentially on multiple datasets with multi-GPU support"""
    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # Create model directory if saving
    if args.save_model and not os.path.exists(args.model_dir):
        os.makedirs(args.model_dir)
    
    logging.info(f"Starting sequential training on {len(args.datasets)} datasets")
    
    # Fixed model path for sequential loading
    fixed_model_path = os.path.join(args.model_dir, "latest_model.pt")
    
    # Create overall progress bar for datasets
    dataset_pbar = tqdm(total=len(args.datasets), desc="Datasets Progress", 
                       position=0, leave=True, dynamic_ncols=True, disable=None)
    
    # Train sequentially on each dataset
    previous_model_state = None
    if len(args.datasets) > 1:
        first = get_dataset_hyperparams(os.path.basename(os.path.normpath(args.datasets[0])))
        use_context = first.entity_context if args.entity_context is None else args.entity_context
        update_context = first.context_updates if args.context_updates is None else args.context_updates
        args.shared_architecture = dict(hidden_dim=first.hidden_dim, attn_dim=first.attn_dim,
                                        entity_context=use_context, context_updates=update_context,
                                        gated=first.gated if args.gated is None else args.gated,
                                        pair_context=first.pair_context if args.pair_context is None else args.pair_context,
                                        n_layer=first.n_layer, num_layers=args.num_layers or first.num_layers)
    for dataset_idx, dataset_path in enumerate(args.datasets):
        logging.info(f"Training on dataset {dataset_idx+1}/{len(args.datasets)}: {dataset_path}")
        
        # Load latest model if it exists and this isn't the first dataset
        if dataset_idx > 0 and os.path.exists(fixed_model_path) and args.save_model:
            checkpoint = torch.load(fixed_model_path, map_location='cpu', weights_only=True)
            previous_model_state = checkpoint['model_state_dict']
            last_dataset = checkpoint.get('last_dataset', 'unknown')
            logging.info(f"Loaded model trained on {last_dataset} for continuing training")
        
        # Train on this dataset with multi-GPU support if requested
        if args.num_gpus > 1:
            # Use multiprocessing to launch multiple GPU processes
            with TemporaryDirectory() as temp:
                args.transfer_path = None
                if not args.save_model and dataset_idx + 1 < len(args.datasets):
                    args.transfer_path = os.path.join(temp, 'best.pt')
                mp.spawn(
                    train_model,
                    args=(args.num_gpus, args, dataset_path, previous_model_state),
                    nprocs=args.num_gpus,
                    join=True
                )
                if args.transfer_path:
                    previous_model_state = torch.load(args.transfer_path, map_location='cpu', weights_only=True)

            # Load the updated model for the next dataset if we're saving models
            if os.path.exists(fixed_model_path) and args.save_model:
                checkpoint = torch.load(fixed_model_path, map_location='cpu', weights_only=True)
                previous_model_state = checkpoint['model_state_dict']
        else:
            # Single GPU training
            previous_model_state = train_model(0, 1, args, dataset_path, previous_model_state)
        
        # Update dataset progress bar
        dataset_pbar.update(1)
        dataset_name = dataset_path.split('/')[-1] if dataset_path.split('/')[-1] else dataset_path.split('/')[-2]
        dataset_pbar.set_description(f"Completed {dataset_idx+1}/{len(args.datasets)}: {dataset_name}")
    
    # Close progress bar
    dataset_pbar.close()
    logging.info("Sequential training complete!")


class Ensemble(torch.nn.ModuleList):
    def forward(self, subs, rels, mode):
        return torch.stack([model(subs, rels, mode) for model in self]).mean(0)


def zero_shot_inference(args):
    """Perform zero-shot inference using a trained model"""
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    
    # Check if model exists
    if not os.path.exists(args.model_path):
        logging.error(f"Model file not found: {args.model_path}")
        return
    
    logging.info(f"Performing zero-shot inference with model: {args.model_path}")
    
    # Load the original model
    # Use weights_only=True for security
    orig_checkpoint = torch.load(args.model_path, map_location=device, weights_only=True)
    orig_state_dict = orig_checkpoint['model_state_dict']
    
    # Create progress bar for datasets
    dataset_pbar = tqdm(total=len(args.datasets), desc="Zero-shot Inference", 
                       position=0, leave=True, dynamic_ncols=True, disable=None)
    
    # Process each dataset
    for dataset_idx, dataset_path in enumerate(args.datasets):
        # Extract dataset name
        dataset_parts = dataset_path.split('/')
        dataset_name = dataset_parts[-1] if dataset_parts[-1] else dataset_parts[-2]
        
        logging.info(f"Zero-shot inference on dataset: {dataset_name}")
        dataset_pbar.set_description(f"Zero-shot on {dataset_name}")
        
        # Initialize data loader
        loader = create_loader(args, dataset_path, dataset_name)
        
        # Get hyperparameters for this dataset
        opts = configure(args, loader, dataset_name, checkpoint_architecture(orig_checkpoint))
        
        # Initialize model
        base_model = BaseModel(opts, loader, device)
        
        # Try to transfer parameters from the original model
        expected = base_model.model.state_dict()
        missing = set(expected) - set(orig_state_dict)
        if missing and all(key.startswith('role_score.') for key in missing):
            with torch.no_grad():
                base_model.model.role_score[-1].weight.zero_()
            logging.info('Using the original zero score for unreachable candidates')
        elif missing:
            raise ValueError('Incomplete checkpoint for zero-shot inference. Use a matching architecture.')
        if any(expected[k].shape != orig_state_dict[k].shape for k in expected.keys() & orig_state_dict.keys()):
            raise ValueError('Incompatible checkpoint dimensions for zero-shot inference')
        success = transfer_compatible_params(base_model.model, orig_state_dict)
        
        if not success:
            logging.warning(f"Model architectures are too different for zero-shot inference on {dataset_name}")
            dataset_pbar.update(1)
            continue
        
        predictor = base_model.model
        if args.ensemble_paths:
            predictor = Ensemble([base_model.model])
            for path in args.ensemble_paths:
                checkpoint = torch.load(path, map_location='cpu', weights_only=True)
                opts = configure(args, loader, dataset_name, checkpoint_architecture(checkpoint))
                member = RED_GNN_induc(opts, loader)
                member.load_state_dict(checkpoint['model_state_dict'])
                predictor.append(member.to(device))
            logging.info(f"Additional ensemble members: {args.ensemble_paths}")

        # Evaluate - FIXED: removed rank parameter
        v_mrr, t_mrr, out_str = base_model.evaluate(predictor, test=not args.validation_only)
        logging.info(f"Zero-shot results on {dataset_name}: {out_str.strip()}")
        dataset_pbar.update(1)
    
    dataset_pbar.close()


def finetune_inference(args):
    """Fine-tune a pre-trained model on new datasets without saving"""
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    
    # Check if model exists
    if not os.path.exists(args.model_path):
        logging.error(f"Model file not found: {args.model_path}")
        return
    
    logging.info(f"Fine-tuning model from: {args.model_path}")
    
    # Load the model once to get its state
    # Use weights_only=True for security
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=True)
    model_state = checkpoint['model_state_dict']
    
    # Create progress bar for datasets
    dataset_pbar = tqdm(total=len(args.datasets), desc="Fine-tuning Datasets", 
                       position=0, leave=True, dynamic_ncols=True, disable=None)
    
    # Process each dataset
    for dataset_idx, dataset_path in enumerate(args.datasets):
        # Extract dataset name
        dataset_parts = dataset_path.split('/')
        dataset_name = dataset_parts[-1] if dataset_parts[-1] else dataset_parts[-2]
        
        output = argparse.Namespace(**vars(args))
        if len(args.datasets) > 1:
            output.model_dir = os.path.join(args.model_dir, dataset_name)
        logging.info(f"Fine-tuning on dataset: {dataset_name}")
        dataset_pbar.set_description(f"Fine-tuning on {dataset_name}")
        
        # Initialize data loader
        loader = create_loader(args, dataset_path, dataset_name)
        
        # Get hyperparameters for this dataset
        opts = configure(args, loader, dataset_name, checkpoint_architecture(checkpoint))
        
        # Initialize model
        base_model = BaseModel(opts, loader, device)
        
        # Try to transfer parameters
        if args.reinitialize:
            logging.info('Random initialization control')
        success = args.reinitialize or transfer_compatible_params(base_model.model, model_state)
        
        if not success:
            logging.warning(f"Model architectures are too different for fine-tuning on {dataset_name}")
            dataset_pbar.update(1)
            continue
        
        # Create progress bar for fine-tuning epochs
        epoch_pbar = tqdm(total=args.finetune_epochs, desc=f"Fine-tuning epochs for {dataset_name}", 
                         position=1, leave=False, dynamic_ncols=True, disable=None)
        
        # Fine-tune the model for specified epochs
        logging.info(f"Fine-tuning for {args.finetune_epochs} epochs...")
        best_mrr, _, best_str = base_model.evaluate(test=False)
        best_epoch = -1
        best_state = deepcopy(base_model.model.state_dict())
        logging.info(f"Before fine-tuning: {best_str.strip()}")
        if args.save_model:
            save_model(base_model.model, base_model.optimizer, base_model.scheduler, best_epoch, dataset_name, output)

        for epoch in range(args.finetune_epochs):
            # FIXED: removed rank parameter
            v_mrr, out_str = base_model.train_batch()
            loader.shuffle_train()
            
            if v_mrr > best_mrr:
                best_mrr = v_mrr
                best_epoch = epoch
                best_state = deepcopy(base_model.model.state_dict())
                best_str = out_str
                if args.save_model:
                    save_model(base_model.model, base_model.optimizer, base_model.scheduler, best_epoch, dataset_name, output)
                epoch_pbar.set_postfix({'MRR': f"{v_mrr:.4f}", 'best_MRR': f"{best_mrr:.4f}"})
                logging.info(f"Epoch {epoch}: {best_str.strip()}")
            
            epoch_pbar.update(1)
            if epoch - best_epoch >= args.early_stopping:
                break

        epoch_pbar.close()
        
        base_model.model.load_state_dict(best_state)
        # Evaluate after fine-tuning (no rank parameter)
        v_mrr, t_mrr, out_str = base_model.evaluate(test=not args.validation_only)
        logging.info(f"Fine-tuned results on {dataset_name}: {out_str.strip()}")
        dataset_pbar.update(1)
    
    dataset_pbar.close()





if __name__ == "__main__":
    main()