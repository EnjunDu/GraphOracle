import argparse
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from load_data import DataLoader
from models import RED_GNN_induc
from train import save_model


TARGETS = ['WN18RR_v1', 'WN18RR_v2', 'WN18RR_v3', 'WN18RR_v4', 'fb237_v1', 'fb237_v2', 'nell_v1']


def excluded_entities(root, targets):
    blocked = set()
    for name in targets:
        with (root / (name + '_ind') / 'entities.txt').open() as f:
            blocked.update(line.split()[0].replace(':', '_') for line in f)
    return blocked


class Source:
    def __init__(self, paths, blocked):
        entities, relations, triples = {}, {}, {}
        for path in paths:
            with path.open() as f:
                for line in f:
                    h, r, t = line.split()
                    h, t = h.replace(':', '_'), t.replace(':', '_')
                    if h in blocked or t in blocked:
                        continue
                    triples[entities.setdefault(h, len(entities)), relations.setdefault(r, len(relations)),
                            entities.setdefault(t, len(entities))] = None
        if not triples:
            raise ValueError(f'Empty graph after exclusions: {paths}')
        self.edges = list(triples)
        self.adj = [[] for _ in entities]
        self.reserved = set()
        for i, (h, _, t) in enumerate(self.edges):
            self.adj[h].append(i)
            self.adj[t].append(i)
        print(paths[0].parent.name, len(entities), 'entities', len(self.edges), 'edges', flush=True)

    def sample(self, size, holdout=False, induced=False, fact_ratio=0.8, retain_entities=False, retain_paths=False):
        selected, seen = {}, set()
        if size > len(self.edges) - len(self.reserved):
            raise ValueError('Source graph too small for requested sample')
        stalled = 0
        while len(selected) < size:
            if stalled == 32:
                remaining = [i for i in range(len(self.edges)) if i not in self.reserved and i not in selected]
                selected.update(dict.fromkeys(random.sample(remaining, size - len(selected))))
                break
            before = len(selected)
            frontier = [random.randrange(len(self.adj)) for _ in range(4)]
            while frontier and len(selected) < size:
                node = frontier.pop()
                if node in seen:
                    continue
                seen.add(node)
                neighbors = self.adj[node]
                if induced:
                    pending = []
                    for i in neighbors:
                        if i in self.reserved:
                            continue
                        h, _, t = self.edges[i]
                        other = t if node == h else h
                        if other in seen:
                            selected[i] = None
                            if len(selected) == size:
                                break
                        else:
                            pending.append(other)
                    frontier.extend(random.sample(pending, min(len(pending), 8)))
                    continue
                for i in random.sample(neighbors, min(len(neighbors), 24)):
                    if i in self.reserved:
                        continue
                    h, _, t = self.edges[i]
                    selected[i] = None
                    frontier.append(t if node == h else h)
                    if len(selected) == size:
                        break
            stalled = stalled + 1 if len(selected) == before else 0
        indices = list(selected)
        if holdout:
            self.reserved.update(indices)
        return Episode(np.array([self.edges[i] for i in indices]), fact_ratio, retain_entities, retain_paths)


class Episode(DataLoader):
    def __init__(self, edges, fact_ratio=0.8, retain_entities=False, retain_paths=False):
        entities, endpoints = np.unique(edges[:, (0, 2)], return_inverse=True)
        relations, r = np.unique(edges[:, 1], return_inverse=True)
        h, t = endpoints.reshape(-1, 2).T
        self.n_ent, self.n_rel = len(entities), len(relations)
        self.total_relations = 2 * self.n_rel + 1
        self.all_triples = np.stack((np.stack((h, r, t), 1), np.stack((t, r + self.n_rel, h), 1)), 1)
        self.train_answers = defaultdict(set)
        for head, rel, tail in self.all_triples.reshape(-1, 3):
            self.train_answers[head, rel].add(tail)
        self.facts = []
        self.has_facts = self.rel_single = self.rel_reverse_only = self.remove_1hop_edges = False
        self.retain_entities = retain_entities
        self.retain_paths = retain_paths
        self.fact_ratio = fact_ratio
        self._device_graphs, self._relation_graphs = {}, {}
        self.shuffle_train()

    def logits(self, model, batch):
        scores = model(batch[:, 0], batch[:, 1])
        rows, cols = [], []
        for i, (h, r, t) in enumerate(batch):
            others = self.train_answers[h, r] - {t}
            rows.extend([i] * len(others))
            cols.extend(others)
        if rows:
            scores[rows, cols] = -torch.inf
        return scores, torch.as_tensor(batch[:, 2], device=scores.device)


@torch.no_grad()
def validate(model, graphs, batch_size):
    model.eval()
    mrr = []
    for graph in graphs:
        model.set_graph(graph)
        ranks = []
        for start in range(0, min(64, graph.n_train), batch_size):
            scores, targets = graph.logits(model, graph.train_data[start:min(start + batch_size, 64)])
            gold = scores.gather(1, targets[:, None])
            ranks.append(0.5 + (scores > gold).sum(1) + 0.5 * (scores == gold).sum(1))
        mrr.append(torch.cat(ranks).reciprocal().mean().item())
    return np.mean(mrr)


def pretrain(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    blocked = excluded_entities(args.data, args.exclude)
    sources = []
    for name in args.sources:
        folder = args.data / (name + '_ind')
        paths = [folder / 'facts.txt'] if (folder / 'facts.txt').is_file() else []
        sources.append(Source(paths + [folder / 'train.txt'], blocked))
    if args.codex:
        sources.append(Source([args.codex], blocked))
    validation = [source.sample(args.edges, True) for source in sources for _ in range(2)]
    args.pretraining = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    args.n_rel = validation[0].n_rel
    model = RED_GNN_induc(args, validation[0]).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=args.lr * 0.1)
    best, losses = -1, []
    for step in range(1, args.steps + 1):
        if (step - 1) % args.batches == 0:
            use_induced = args.induced == 1 or (args.induced > 0 and random.random() < args.induced)
            graph = random.choice(sources).sample(args.edges, induced=use_induced, fact_ratio=args.fact_ratio,
                                                  retain_entities=args.retain_entities, retain_paths=args.retain_paths)
            batches = iter(np.array_split(graph.train_data[:args.batch_size * args.batches], args.batches))
        if model.loader is not graph:
            model.set_graph(graph)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(*graph.logits(model, next(batches)))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        losses.append(loss.detach())
        if step % args.interval == 0 or step == args.steps:
            score = validate(model, validation, args.batch_size)
            if score > best:
                best = score
                model.set_graph(graph)
                save_model(model, optimizer, scheduler, step, 'pretrain', args)
            print(f'step={step} loss={torch.stack(losses).mean().item():.4f} valid={score:.5f} best={best:.5f}', flush=True)
            losses.clear()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path(__file__).parent / 'data')
    parser.add_argument('--sources', nargs='+', default=['WN18RR', 'fb15k-237', 'nell'])
    parser.add_argument('--codex', type=Path)
    parser.add_argument('--exclude', nargs='+', default=TARGETS)
    parser.add_argument('--model_dir', default='pretrained')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--edges', type=int, default=640)
    parser.add_argument('--fact_ratio', type=float, default=0.8)
    parser.add_argument('--induced', type=float, nargs='?', const=1.0, default=0.0,
                        help='Fraction of episodes that retain all edges between visited entities up to the edge budget')
    parser.add_argument('--batches', type=int, default=8)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--interval', type=int, default=200)
    parser.add_argument('--lr', type=float, default=0.002)
    parser.add_argument('--n_layer', type=int, default=5)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--hidden_dim', type=int, default=32)
    parser.add_argument('--act', choices=['relu', 'tanh', 'idd'], default='relu')
    parser.add_argument('--retain_paths', action='store_true')
    parser.add_argument('--retain_entities', action='store_true')
    parser.add_argument('--neighbor_context', action='store_true')
    parser.add_argument('--nonbacktracking', action='store_true')
    parser.add_argument('--cardinality', action='store_true')
    parser.add_argument('--walk_context', action='store_true')
    parser.add_argument('--pair_context', action='store_true')
    parser.add_argument('--gated', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.set_defaults(keep_history=False, entity_context=True, context_updates=True,
                        attn_dim=5, dropout=0.1, num_heads=8, num_negatives=0)
    options = parser.parse_args()
    if options.lr <= 0 or min(options.n_layer, options.num_layers, options.hidden_dim) <= 0:
        parser.error('Invalid architecture or learning rate')
    if min(options.interval, options.steps, options.batches, options.batch_size) < 1 or options.edges < 5:
        parser.error('Invalid training schedule')
    if not 0 <= options.induced <= 1:
        parser.error('Expected a sampling probability in [0, 1]')
    if not 0 < options.fact_ratio < 1 or int(options.edges * options.fact_ratio) < 1:
        parser.error('Need nonempty support and query sets')
    if options.batch_size * options.batches > 2 * (options.edges - int(options.edges * options.fact_ratio)):
        parser.error('Increase --edges or reduce --batch_size or --batches')
    if options.nonbacktracking:
        options.walk_context = True
    if options.cardinality or options.neighbor_context:
        options.pair_context = True
    pretrain(options)
