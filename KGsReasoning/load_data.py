import os
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
import numpy as np
from collections import defaultdict


class DataLoader:
    def __init__(self, task_dir, rel_single=False, rel_reverse_only=False, fact_ratio=0.9, remove_1hop_edges=False,
                 test_with_valid=False, retain_entities=False, retain_paths=False):
        # We only need the inductive directory
        task_dir = os.path.normpath(task_dir)
        self.ind_dir = task_dir if task_dir.endswith('_ind') else task_dir + '_ind'
        if not 0 < fact_ratio < 1:
            raise ValueError('fact_ratio must be between 0 and 1')
        self.retain_entities = retain_entities
        self.retain_paths = retain_paths
        self.rel_single = rel_single
        self.rel_reverse_only = rel_reverse_only
        self.fact_ratio = fact_ratio
        self.remove_1hop_edges = remove_1hop_edges

        # Read inductive entities and relations
        with open(os.path.join(self.ind_dir, 'entities.txt')) as f:
            self.entity2id = dict()
            for line in f:
                entity, eid = line.strip().split()
                self.entity2id[entity] = int(eid)

        with open(os.path.join(self.ind_dir, 'relations.txt')) as f:
            self.relation2id = dict()
            id2relation = []
            n_rel = 0
            for line in f:
                relation, rid = line.strip().split()
                self.relation2id[relation] = int(rid)
                id2relation.append(relation)
                n_rel += 1

            self.has_msg = os.path.isfile(os.path.join(self.ind_dir, 'msg.txt'))
            self.has_facts = os.path.isfile(os.path.join(self.ind_dir, 'facts.txt'))
            for filename in ('facts.txt', 'msg.txt'):
                path = os.path.join(self.ind_dir, filename)
                if os.path.isfile(path):
                    with open(path) as graph:
                        for line in graph:
                            h, r, t = line.split()
                            for entity in (h, t):
                                self.entity2id.setdefault(entity, len(self.entity2id))
                            if r not in self.relation2id:
                                self.relation2id[r] = n_rel
                                id2relation.append(r)
                                n_rel += 1

            # Add inverse and self-loop relations
            for i in range(n_rel):
                id2relation.append(id2relation[i] + '_inv')
            id2relation.append('idd')
            self.id2relation = id2relation

            # Total relations count = original + inverse + self-loop
            self.total_relations = 2 * n_rel + 1

        self.n_ent = len(self.entity2id)
        self.n_rel = n_rel
        self.n_ent_ind = self.n_ent  # Same as n_ent since we only use inductive mode

        # Read inductive data only
        self.ind_train_original = self.read_triples('train.txt')
        self.ind_valid = self.read_triples('valid.txt')
        self.ind_test = self.read_triples('test.txt')

        # Store all triples for shuffle_train
        self.facts = self.read_triples('facts.txt') if self.has_facts else []
        self.support = self.read_triples('msg.txt') if self.has_msg else self.facts + self.ind_train_original
        self.all_triples = np.asarray(self.ind_train_original, dtype=np.int64).reshape(-1, 2, 3)
        if not self.has_facts:
            _, indices = np.unique(self.all_triples[:, 0], axis=0, return_index=True)
            self.all_triples = self.all_triples[np.sort(indices)]
        if self.has_msg:
            if set(map(tuple, self.support)).intersection(map(tuple, self.ind_valid + self.ind_test)):
                raise ValueError('Message graph contains evaluation targets')
            endpoints = {h for h, _, _ in self.support}
            if any(h not in endpoints for h, _, _ in self.ind_valid + self.ind_test):
                raise ValueError('Query entities missing from msg.txt')
        self.train_entities = np.unique(np.asarray(self.facts + self.ind_train_original)[:, 0])
        self.eval_entities = np.unique(np.asarray(self.support)[:, 0]) if self.has_msg else np.arange(self.n_ent)
        self.train_answers = defaultdict(set)
        for h, r, t in self.facts + self.ind_train_original:
            self.train_answers[h, r].add(t)
        if any(t in self.train_answers.get((h, r), ()) for h, r, t in self.ind_test + self.ind_valid):
            raise ValueError('Training triples overlap with evaluation targets')
        self._device_graphs = {}
        self._relation_graphs = {}

        # Initialize train data with original triples
        self.ind_train = self.ind_train_original

        # Create filters for evaluation
        self.val_filters = self.get_filter('valid')
        self.tst_filters = self.get_filter('test')

        # Convert sets to lists for easier handling
        for filt in self.val_filters:
            self.val_filters[filt] = list(self.val_filters[filt])
        for filt in self.tst_filters:
            self.tst_filters[filt] = list(self.tst_filters[filt])

        # Build relation graphs BEFORE calling shuffle_train
        # Fix: use training edges (not target edges) for validation/test relation graphs
        # to avoid data leakage - target edges should never be in the message-passing graph
        self.valid_relation_edges = self._build_relation_graph(self.support)
        if test_with_valid:
            self.test_relation_edges = self._build_relation_graph(self.support + self.ind_valid)
        else:
            self.test_relation_edges = self.valid_relation_edges
        self.train_relation_edges = None
        self.relation_edges = self.train_relation_edges

        # AFTER setting up relation_edges, call shuffle_train
        self.shuffle_train()

        # Load graphs for each mode
        # Fix: use training edges for validation graph, and training+validation edges for test graph
        # to prevent data leakage (target edges must NOT be in the message-passing graph)
        self.valid_KG, self.valid_sub = self.load_graph(self.support, 'valid')
        if test_with_valid:
            self.test_KG, self.test_sub = self.load_graph(self.support + self.ind_valid, 'test')
        else:
            self.test_KG, self.test_sub = self.valid_KG, self.valid_sub

        # Prepare validation and test data
        self.valid_q, self.valid_a = self.load_query(self.ind_valid)
        self.test_q, self.test_a = self.load_query(self.ind_test)

        self.n_valid = len(self.valid_q)
        self.n_test = len(self.test_q)

        print('n_train:', self.n_train, 'n_valid:', self.n_valid, 'n_test:', self.n_test)

    def read_triples(self, filename):
        """Read triples from the specified file in inductive directory"""
        triples = []
        with open(os.path.join(self.ind_dir, filename)) as f:
            for line in f:
                h, r, t = line.strip().split()
                h, r, t = self.entity2id[h], self.relation2id[r], self.entity2id[t]
                triples.append([h, r, t])
                triples.append([t, r + self.n_rel, h])  # Add inverse relation
        return triples

    def _build_relation_graph(self, triples):
        """Build relation graph based on given triples"""
        h, r, t = np.asarray(triples, dtype=np.int64).reshape(-1, 3).T

        # Collect relation patterns
        shape = (self.n_ent, self.total_relations)
        values = np.ones(len(r), dtype=np.float32)
        incoming = csr_matrix((values, (t, r)), shape=shape)
        outgoing = csr_matrix((values, (h, r)), shape=shape)

        # Build relation edges
        dependencies = incoming.sign().T @ outgoing.sign()
        if self.rel_reverse_only:
            dependencies = dependencies.T
        elif not self.rel_single:
            dependencies = dependencies.maximum(dependencies.T)  # Bidirectional connection

        # Convert to tensor format and add self-loops
        dependencies.setdiag(1)

        # Combine edges and remove duplicates
        edges = torch.from_numpy(np.stack(dependencies.nonzero())).long()
        distance = shortest_path(dependencies, directed=True, unweighted=True)
        heads, tails = outgoing.sign(), incoming.sign()
        pair_ids = np.unique(h * self.n_ent + t, return_inverse=True)[1]
        pairs = csr_matrix((values, (pair_ids, r)), shape=(len(r), self.total_relations)).sign()

        def overlap(left, right):
            counts = (left.T @ right).toarray()
            totals = np.asarray(left.sum(0)).T
            return counts / np.maximum(totals, 1)

        features = []
        for left, right in ((heads, heads), (tails, tails), (tails, heads), (pairs, pairs)):
            features.extend([overlap(left, right), overlap(right, left).T])
        inverse = np.roll(np.eye(2 * self.n_rel, dtype=np.float32), self.n_rel, axis=1)
        features.append(np.pad(inverse, (0, 1)))
        counts = incoming.tocoo()
        with torch.sparse.check_sparse_tensor_invariants():
            incidence = torch.sparse_coo_tensor(
                np.stack((counts.row, counts.col)), np.log1p(counts.data), shape
            ).coalesce()
        return edges, torch.tensor(distance, dtype=torch.float32), torch.from_numpy(np.stack(features, -1)), incidence

    def set_mode(self, mode, device=None):
        """Set the current mode and update relation edges accordingly"""
        if mode == 'train':
            self.relation_edges = self.train_relation_edges
        elif mode == 'valid':
            self.relation_edges = self.valid_relation_edges
        elif mode == 'test':
            self.relation_edges = self.test_relation_edges
        else:
            raise ValueError(f"Unknown mode: {mode}")
        if device is None or device.type == 'cpu':
            return self.relation_edges
        key = (mode, device)
        if key not in self._relation_graphs:
            self._relation_graphs[key] = tuple(x.to(device) for x in self.relation_edges)
        return self._relation_graphs[key]

    def load_graph(self, triples, mode):
        """Load graph for specified mode"""
        KG = np.asarray(triples, dtype=np.int64).reshape(-1, 3)
        # Add self-loops for entities
        idd = np.concatenate([
            np.expand_dims(np.arange(self.n_ent), 1),
            2 * self.n_rel * np.ones((self.n_ent, 1), dtype=np.int64),
            np.expand_dims(np.arange(self.n_ent), 1)
        ], 1)
        KG = np.concatenate([KG, idd], 0)

        KG = KG[KG[:, 0].argsort(kind='stable')]
        offsets = np.bincount(KG[:, 0], minlength=self.n_ent).cumsum()
        return torch.from_numpy(KG), torch.from_numpy(np.r_[0, offsets])

    def load_query(self, triples):
        """Prepare query-answer pairs from triples"""
        triples.sort(key=lambda x: (x[0], x[1]))
        trip_hr = defaultdict(lambda: list())

        for trip in triples:
            h, r, t = trip
            trip_hr[(h, r)].append(t)

        queries = []
        answers = []
        for key in trip_hr:
            queries.append(key)
            answers.append(np.array(trip_hr[key]))
        return np.asarray(queries), answers

    def walk_graph(self, mode, device):
        graph = getattr(self, mode + '_KG')
        if not hasattr(self, '_walk_graphs'):
            self._walk_graphs = {}
        key = (mode, device)
        cached = self._walk_graphs.get(key)
        if cached is None or cached[0] is not graph:
            h, r, t = graph.numpy().T
            keep = r != 2 * self.n_rel
            values = np.ones(keep.sum(), dtype=np.float32)
            edges = csr_matrix((values, (t[keep], h[keep])), shape=(self.n_ent, self.n_ent)).sign()
            degree = np.asarray(edges.sum(axis=0)).ravel().clip(min=1)
            edges = edges.tocoo()
            transition = torch.sparse_coo_tensor(
                np.stack((edges.row, edges.col)), 1 / degree[edges.col], edges.shape
            ).coalesce().to(device)
            self._walk_graphs[key] = graph, transition, torch.from_numpy(degree).to(device)
        return self._walk_graphs[key][1:]

    def get_neighbors(self, nodes, mode='train'):
        """Get neighbor nodes based on current mode"""
        if mode == 'train':
            KG = self.train_KG
            M_sub = self.train_sub
        elif mode == 'valid':
            KG = self.valid_KG
            M_sub = self.valid_sub
        elif mode == 'test' or mode == 'inductive':  # Keep 'inductive' for compatibility
            KG = self.test_KG
            M_sub = self.test_sub
        else:
            raise ValueError(f"Unknown mode: {mode}")

        nodes = torch.as_tensor(nodes, dtype=torch.long)
        key = (mode, nodes.device)
        if key not in self._device_graphs:
            self._device_graphs[key] = KG.to(nodes.device), M_sub.to(nodes.device)
        triples, offsets = self._device_graphs[key]
        start = offsets[nodes[:, 1]]
        degree = offsets[nodes[:, 1] + 1] - start
        head_index = torch.repeat_interleave(degree)
        edge_ids = (start + degree - degree.cumsum(0))[head_index]
        edge_ids += torch.arange(len(head_index), device=nodes.device)
        batch = nodes[head_index, 0]
        sampled_edges = torch.cat((batch[:, None], triples[edge_ids]), 1)  # (batch_idx, head, rela, tail)

        # Index to nodes
        keys, tail_index = torch.unique(batch * self.n_ent + sampled_edges[:, 3], return_inverse=True)
        tail_nodes = torch.stack((keys // self.n_ent, keys % self.n_ent), 1)
        old_nodes_new_idx = tail_index[degree.cumsum(0) - 1]

        sampled_edges = torch.cat([sampled_edges, head_index.unsqueeze(1), tail_index.unsqueeze(1)], 1)

        return tail_nodes, sampled_edges, old_nodes_new_idx

    def get_batch(self, batch_idx, data='train'):
        """Get batch of data based on current mode"""
        if data == 'train':
            return self.train_data[batch_idx]

        if data == 'valid':
            query = np.asarray(self.valid_q)
            answer = self.valid_a
        elif data == 'test':
            query = np.asarray(self.test_q)
            answer = self.test_a
        else:
            raise ValueError(f"Unknown data mode: {data}")

        subs = query[batch_idx, 0]
        rels = query[batch_idx, 1]
        objs = np.zeros((len(batch_idx), self.n_ent))

        # Process each answer separately since they may have different lengths
        for i, idx in enumerate(batch_idx):
            objs[i][answer[idx]] = 1

        return subs, rels, objs

    def spanning_forest(self):
        parents = list(range(self.n_ent))
        sizes = [1] * self.n_ent

        def root(i):
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i

        keep = np.zeros(len(self.all_triples), dtype=bool)
        for i, (h, t) in enumerate(self.all_triples[:, 0, ::2].tolist()):
            a, b = root(h), root(t)
            if a != b:
                if sizes[a] < sizes[b]:
                    a, b = b, a
                parents[b] = a
                sizes[a] += sizes[b]
                keep[i] = True
        return keep

    def shuffle_train(self):
        """
        Shuffle training data and split into fact and train data based on fact_ratio.
        - fact_data: Used to build the knowledge graph (KG)
        - train_data: Used as training queries for model training
        """
        # Shuffle all triples
        n_all = len(self.all_triples)
        rand_idx = np.random.permutation(n_all)
        self.all_triples = self.all_triples[rand_idx]

        # Split data based on fact_ratio
        bar = 0 if self.has_facts else int(n_all * self.fact_ratio)
        if self.retain_paths and bar:
            forest = self.spanning_forest()
            self.all_triples = self.all_triples[np.argsort(~forest, kind='stable')]
        elif self.retain_entities and bar:
            endpoints = self.all_triples[:, 0, ::2].reshape(-1)
            first = np.unique(endpoints, return_index=True)[1] // 2
            covered = np.zeros(n_all, dtype=bool)
            covered[first] = True
            self.all_triples = self.all_triples[np.argsort(~covered, kind='stable')]
        fact_data = self.facts + self.all_triples[:bar].reshape(-1, 3).tolist()
        train_data = self.all_triples[bar:].reshape(-1, 3)
        train_data = train_data[np.random.permutation(len(train_data))]

        # Handle potential 1-hop edge removal if requested
        if self.remove_1hop_edges:
            print('==> removing 1-hop links...')
            tmp_index = set()

            # Mark edges in training data
            for h, r, t in train_data:
                tmp_index.add((h, t))

            # Filter fact data to remove edges that would create 1-hop paths
            filtered_fact_data = []
            for h, r, t in fact_data:
                if (h, t) not in tmp_index:  # Only keep edges not present in training data
                    filtered_fact_data.append([h, r, t])

            fact_data = filtered_fact_data
            print('==> done removing 1-hop links')

        # Key fix: Use only fact_data for KG building and train_data for training
        if self.has_facts and not self.remove_1hop_edges and self.train_relation_edges is not None:
            self.train_data = train_data
            return
        self.ind_train = fact_data  # Using only fact_data to build the KG
        self.train_data = np.array(train_data)  # Using only train_data for training
        self.n_train = len(self.train_data)

        # Rebuild the training graph using only fact_data
        self.train_KG, self.train_sub = self.load_graph(self.ind_train, 'train')
        self.train_relation_edges = self._build_relation_graph(self.ind_train)
        self._relation_graphs = {k: v for k, v in self._relation_graphs.items() if k[0] != 'train'}
        self._device_graphs = {k: v for k, v in self._device_graphs.items() if k[0] != 'train'}
        self.relation_edges = self.train_relation_edges


    def get_filter(self, data='valid'):
        """Get filters for evaluation"""
        queries = self.ind_valid if data == 'valid' else self.ind_test
        filters = {(h, r): set() for h, r, _ in queries}
        if data == 'valid':
            # For validation, add train and valid answers
            for triple in self.support:
                h, r, t = triple
                if (h, r) in filters:
                    filters[h, r].add(t)
            for triple in self.ind_valid:
                h, r, t = triple
                if (h, r) in filters:
                    filters[h, r].add(t)
        else:  # test
            # For testing, add train, valid, and test answers
            for triple in self.support:
                h, r, t = triple
                if (h, r) in filters:
                    filters[h, r].add(t)
            for triple in self.ind_valid:
                h, r, t = triple
                if (h, r) in filters:
                    filters[h, r].add(t)
            for triple in self.ind_test:
                h, r, t = triple
                if (h, r) in filters:
                    filters[h, r].add(t)
        return filters