import argparse
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
WORD_BASE = '--sources WN18RR --gated --act idd --pair_context --walk_context'
WORD = WORD_BASE + ' --interval 500'
FIVE = WORD + ' --steps 16500 --edges 1800 --batches 16'
SEVEN = WORD + ' --n_layer 7'
SAMPLED = WORD_BASE + ' --interval 400 --edges 1800 --batches 16 --induced'
PRETRAINING = {
    'induced': FIVE + ' --induced',
    'word': FIVE,
    'deep': SEVEN + ' --steps 9500 --edges 2400 --batches 24',
    'deep_induced': SEVEN + ' --steps 7500 --edges 1800 --batches 16 --induced',
    'mixed': '--steps 10000 --edges 480 --batches 6 --interval 500',
    'walk': ('--steps 10500 --edges 480 --batches 6 --interval 500 '
             '--gated --act idd --pair_context --walk_context'),
    'wn_degree': FIVE + ' --induced --cardinality',
    'wn_neighbor_trails': SAMPLED + ' --steps 13200 --neighbor_context --cardinality --nonbacktracking',
    'wn_neighbors': SAMPLED + ' --steps 13200 --neighbor_context',
    'wn_trails': FIVE + ' --induced --nonbacktracking',
}
CODEX = {'mixed', 'walk'}
RECIPES = {
    'induced': ('induced', 0.0015, 50, 12, ''),
    'word': ('word', 0.0015, 50, 12, ''),
    'deep': ('deep', 0.0014, 38, 10, ''),
    'deep_induced': ('deep_induced', 0.0014, 34, 10, ''),
    'mixed': ('mixed', 0.001, 22, 8, ''),
    'walk': ('walk', 0.001, 24, 8, ''),
    'wn_degree': ('wn_degree', 0.0015, 50, 12, ''),
    'wn_trails': ('wn_trails', 0.0015, 50, 12, ''),
    'wn_neighbors': ('wn_neighbors', 0.0015, 42, 10, ''),
    'wn_neighbor_trails': ('wn_neighbor_trails', 0.0015, 42, 10, ''),
    'wn_spanning': ('induced', 0.0015, 50, 12, '--retain_paths'),
    'wn_ranking': ('induced', 0.0015, 50, 12, '--retain_entities --rank_weight 4'),
    'wn_balanced_rank': ('induced', 0.001, 38, 10, '--retain_entities --hard_negatives 8 --fact_ratio 0.92 --rank_weight 6'),
    'wn_degree_rank': ('wn_degree', 0.001, 32, 10, '--retain_entities --rank_weight 4'),
    'kg_balanced': ('mixed', 0.001, 22, 8, '--retain_entities --hard_negatives 8'),
}
PREVIOUS = {
    'WN18RR_v1': (['induced'], 0.0),
    'WN18RR_v2': (['induced'], 0.0),
    'WN18RR_v3': (['induced', 'deep', 'deep_induced'], 0.0),
    'WN18RR_v4': (['word'], 0.5),
    'fb237_v1': (['mixed'], 0.5),
    'fb237_v2': (['walk'], 0.5),
    'nell_v1': (['scratch'], 0.0),
}
PRESETS = {
    **PREVIOUS,
    'WN18RR_v1': (['wn_spanning', 'wn_neighbor_trails', 'wn_balanced_rank'], 0.0),
    'WN18RR_v2': (['wn_trails', 'wn_ranking', 'wn_degree_rank'], 0.0),
    'WN18RR_v3': (['wn_neighbors', 'wn_neighbor_trails', 'wn_degree', 'wn_balanced_rank', 'wn_ranking'], 0.0),
}
TRIAL = {**PRESETS, 'nell_v1': (['kg_balanced'], 0.0)}
SINGLES = {
    'WN18RR_v1': (['wn_spanning'], 0.25),
    'WN18RR_v3': (['wn_neighbors'], 0.25),
}


def recipe(dataset, args):
    presets = PREVIOUS if args.previous else TRIAL if args.trial else PRESETS
    names, weight = presets[dataset]
    if args.single:
        if not args.previous and dataset in SINGLES:
            return SINGLES[dataset]
        return names[:1], weight
    return names, weight


def run(args):
    env = os.environ.copy()
    if args.cpu:
        env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')

    def execute(script, directory, *options):
        command = [sys.executable, HERE / script, '--seed', args.seed, *options]
        print(subprocess.list2cmdline(list(map(str, command))), flush=True)
        if not args.dry_run:
            directory.mkdir(parents=True, exist_ok=True)
            subprocess.run(list(map(str, command)), cwd=directory, env=env, check=True)

    data = args.data.resolve()
    output = args.output.resolve()
    trained = set()
    for dataset in dict.fromkeys(args.datasets):
        names, weight = recipe(dataset, args)
        checkpoints = []
        for name in names:
            target = output / dataset / name
            path = target / 'latest_model.pt'
            checkpoints.append(path)
            if args.evaluate_only:
                if not path.is_file() and not args.dry_run:
                    raise FileNotFoundError(path)
                continue
            if name == 'scratch':
                flags = ['--mode', 'train', '--pair_context', '--gated', '--max_epochs', 65]
            else:
                key, lr, epochs, patience, options = RECIPES[name]
                source = output / 'pretraining' / key
                if key not in trained:
                    extra = ['--codex', args.codex.resolve()] if key in CODEX else []
                    execute('pretrain.py', source, '--data', data, '--model_dir', source,
                            *PRETRAINING[key].split(), *extra)
                    trained.add(key)
                flags = ['--mode', 'finetune', '--model_path', source / 'latest_model.pt',
                         '--lr', lr, '--finetune_epochs', epochs, '--early_stopping', patience, *options.split()]
            execute('train.py', target, *flags, '--datasets', data / dataset,
                    '--model_dir', target, '--save_model', '--validation_only')
        extra = ['--ensemble_paths', *checkpoints[1:]] if len(checkpoints) > 1 else []
        if args.validation_only:
            extra.append('--validation_only')
        execute('train.py', output / dataset, '--mode', 'zero-shot', '--datasets', data / dataset,
                '--model_path', checkpoints[0], '--rule_weight', weight, *extra)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('datasets', nargs='+', choices=PRESETS)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data', type=Path, default=HERE / 'data')
    parser.add_argument('--codex', type=Path, help='CoDEx-M train.txt for multi-graph pretraining')
    parser.add_argument('--output', type=Path, default=Path('experiments'))
    parser.add_argument('--cpu', action='store_true')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--previous', action='store_true', help='Use the previous training presets')
    group.add_argument('--trial', action='store_true', help='Use the full validation-selected experiment')
    parser.add_argument('--single', action='store_true')
    parser.add_argument('--dry_run', action='store_true')
    parser.add_argument('--validation_only', action='store_true')
    parser.add_argument('--evaluate_only', action='store_true')
    options = parser.parse_args()
    required = {key for d in options.datasets for key in recipe(d, options)[0] if key in RECIPES}
    if not options.evaluate_only and any(RECIPES[key][0] in CODEX for key in required):
        if not options.codex or not options.codex.is_file():
            parser.error('Supply --codex with the CoDEx-M training file')
    run(options)
