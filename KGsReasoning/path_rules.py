import numpy as np
from scipy.sparse import csr_matrix


def relation_paths(triples, n_entities, n_relations, hops):
    head, rel, tail = triples[triples[:, 0].argsort(kind='stable')].T
    degree = np.bincount(head, minlength=n_entities)
    offset = degree.cumsum() - degree
    route = (head, tail)
    sequence = rel
    yield head * n_entities + tail, sequence
    for _ in range(hops - 1):
        last = route[-1]
        counts = degree[last]
        path = np.repeat(np.arange(len(last)), counts)
        edge = np.repeat(offset[last] + counts - counts.cumsum(), counts) + np.arange(len(path))
        valid = np.ones(len(path), dtype=bool)
        for node in route[:-1]:
            valid &= node[path] != tail[edge]
        path, edge = path[valid], edge[valid]
        if not len(path):
            break
        route = tuple(node[path] for node in route) + (tail[edge],)
        sequence = sequence[path] * n_relations + rel[edge]
        yield route[0] * n_entities + route[-1], sequence


def rule_table(triples, n_entities, n_relations, hops):
    heads, rels, tails = triples.T
    direct = heads * n_entities + tails
    for pairs, sequence in relation_paths(triples, n_entities, n_relations, hops):
        keys, rows = np.unique(np.concatenate((pairs, direct)), return_inverse=True)
        codes, cols = np.unique(sequence, return_inverse=True)
        paths = csr_matrix((np.ones(len(cols), np.float32), (rows[:len(pairs)], cols)),
                           shape=(len(keys), len(codes))).sign()
        labels = csr_matrix((np.ones(len(rels), np.float32), (rows[len(pairs):], rels)),
                            shape=(len(keys), n_relations)).sign()
        evidence = (labels.T @ paths).tocsr()
        totals = np.asarray(paths.sum(axis=0)).ravel()
        evidence.data /= totals[evidence.indices] + 3
        yield keys, paths, evidence


class PathRules:
    def __init__(self, graph, n_entities, n_relations, hops=3):
        self.n_entities = n_entities
        kg = graph.numpy()
        triples = kg[(kg[:, 1] < 2 * n_relations) & (kg[:, 0] != kg[:, 2])]
        self.tables = list(rule_table(triples, n_entities, 2 * n_relations, hops))

    def score(self, heads, relations):
        scores = np.zeros((len(heads), self.n_entities), dtype=np.float32)
        for keys, paths, evidence in self.tables:
            offsets = np.searchsorted(keys, np.asarray(heads)[:, None] * self.n_entities + [0, self.n_entities])
            counts = offsets[:, 1] - offsets[:, 0]
            batch = np.repeat(np.arange(len(heads)), counts)
            rows = np.repeat(offsets[:, 1] - counts.cumsum(), counts) + np.arange(len(batch))
            entries = paths[rows].tocoo()
            rels = np.asarray(relations)[batch[entries.row]]
            if len(rels):
                support = np.asarray(evidence[rels, entries.col]).ravel()
                weight = np.bincount(entries.row, weights=support, minlength=len(rows))
                scores[batch, keys[rows] % self.n_entities] += weight
        return np.log1p(100 * scores)
