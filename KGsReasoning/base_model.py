# base_model.py

import torch
import numpy as np
import time
import logging

from torch.optim import AdamW
from torch.optim.lr_scheduler import ExponentialLR
from models import RED_GNN_induc
from utils import cal_ranks, cal_performance
from tqdm import tqdm


class BaseModel(object):
    def __init__(self, args, loader, device=None):
        self.model = RED_GNN_induc(args, loader)
        # Don't move to CUDA here - will be done when training
        
        self.loader = loader
        self.n_ent = loader.n_ent
        self.rule_weight = getattr(args, 'rule_weight', 0.)
        self.fit_rules = getattr(args, 'fit_rules', False)
        self.rule_hops = getattr(args, 'rule_hops', 3)
        self._rules = {}
        self.n_batch = args.n_batch

        self.n_train = loader.n_train
        self.n_valid = loader.n_valid
        self.n_test = loader.n_test
        self.n_layer = args.n_layer

        if device is not None:
            self.model.to(device)
        self.sampler = np.random.RandomState(args.seed) if torch.distributed.is_initialized() else np.random
        self.hard_negatives = getattr(args, 'hard_negatives', 0)
        self.rank_weight = getattr(args, 'rank_weight', 0.)
        self.num_negatives = getattr(args, 'num_negatives', 64)
        self.optimizer = AdamW(self.model.parameters(), lr=args.lr, weight_decay=args.lamb)
        self.scheduler = ExponentialLR(self.optimizer, args.decay_rate)
        self.t_time = 0 

    def train_batch(self, ddp_model=None):
        """
        Train for one epoch - supports both standard and DDP models
        """
        epoch_loss = 0
        batch_size = self.n_batch
        distributed = torch.distributed.is_initialized()
        rank = torch.distributed.get_rank() if distributed else 0
        world = torch.distributed.get_world_size() if distributed else 1
        n_batch = (self.n_train + batch_size * world - 1) // (batch_size * world)

        t_time = time.time()
        
        # Use DDP model if provided, otherwise use regular model
        model_to_train = ddp_model if ddp_model is not None else self.model
        model_to_train.train()
        self.model.reset_cache()
        
        # Show progress bar
        iterator = tqdm(range(n_batch), desc="Training Batches", 
                      position=1, leave=False, dynamic_ncols=True, disable=None)
        
        for i in iterator:
            start = (i * world + rank) * batch_size
            batch_idx = np.arange(start, start + batch_size) % self.n_train
            if not distributed:
                batch_idx = batch_idx[:self.n_train - start]
            triple = self.loader.get_batch(batch_idx)

            self.optimizer.zero_grad()
            
            # Forward pass in train mode
            scores = model_to_train(triple[:, 0], triple[:, 1], mode='train')
            if self.fit_rules:
                bias = self.rule_scores(triple[:, 0], triple[:, 1], 'train')
                scores = scores + torch.as_tensor(bias, device=scores.device)

            # Get device for tensor operations
            device = scores.device
            
            # Calculate loss
            candidates = self.loader.train_entities
            if self.num_negatives:
                negatives = self.sampler.choice(candidates, (len(triple), self.num_negatives))
                for row, (h, r, _) in zip(negatives, triple):
                    answers = self.loader.train_answers[h, r]
                    if len(answers) >= len(candidates):
                        raise ValueError('No negative candidates for training query')
                    while True:
                        invalid = np.isin(row, list(answers))
                        if not invalid.any():
                            break
                        row[invalid] = self.sampler.choice(candidates, invalid.sum())
                candidates = np.column_stack((triple[:, 2], negatives))
                logits = scores.gather(1, torch.as_tensor(candidates, device=device))
            else:
                logits = scores[:, torch.as_tensor(candidates, device=device)]
                for i_row, (h, r, t) in enumerate(triple):
                    others = list(self.loader.train_answers[h, r] - {t})
                    logits[i_row, np.searchsorted(candidates, others)] = -torch.inf
            targets = np.zeros(len(triple), dtype=np.int64) if self.num_negatives else np.searchsorted(candidates, triple[:, 2])
            indices = torch.as_tensor(targets, device=device)
            loss = torch.nn.functional.cross_entropy(logits, indices)
            if (self.hard_negatives or self.rank_weight) and logits.shape[1] > 1:
                positive = logits.gather(1, indices[:, None])
                negatives = logits.scatter(1, indices[:, None], -torch.inf)
                if self.hard_negatives:
                    count = min(self.hard_negatives, logits.shape[1] - 1)
                    difficult = negatives.topk(count, dim=1).values
                    loss = loss + torch.nn.functional.softplus(difficult - positive + 1.0).mean()
                if self.rank_weight:
                    soft_rank = 1 + torch.sigmoid(2 * (negatives - positive)).sum(dim=1)
                    loss = loss + self.rank_weight * (1 - soft_rank.reciprocal().mean())

            # Backward pass
            loss.backward()

            # Avoid NaNs in parameters
            norm = torch.nn.utils.clip_grad_norm_(model_to_train.parameters(), 5.0)
            flag = not torch.isfinite(norm)  # Find NaN values
            if flag:
                raise FloatingPointError("Non-finite gradient norm")
            self.optimizer.step()

            epoch_loss += loss.detach()
            
            # Update progress bar
            if not iterator.disable:
                iterator.set_postfix({'loss': f"{loss.item():.4f}"})
        
        self.scheduler.step()
        self.t_time += time.time() - t_time

        # Run evaluation
        v_mrr, _, out_str = self.evaluate(model_to_train, test=False)
        return v_mrr, out_str

    def rule_scores(self, subs, rels, mode):
        from path_rules import PathRules
        graph = getattr(self.loader, mode + '_KG')
        key = 'train' if mode == 'train' else 'eval'
        if key not in self._rules or self._rules[key][0] is not graph:
            self._rules[key] = graph, PathRules(graph, self.n_ent, self.loader.n_rel, self.rule_hops)
        return self.rule_weight * self._rules[key][1].score(subs, rels)

    def predict(self, model, subs, rels, mode):
        scores = model(subs, rels, mode=mode).cpu().numpy()
        if self.rule_weight:
            scores += self.rule_scores(subs, rels, mode)
        return scores

    def evaluate(self, model_to_eval=None, test=True):
        """
        Evaluate on validation and test sets
        """
        batch_size = self.n_batch
        
        # Use provided model or default model
        model = model_to_eval if model_to_eval is not None else self.model
        
        # Switch to evaluation mode
        model.eval()
        self.model.reset_cache()
        i_time = time.time()

        # Validation phase
        n_data = self.n_valid
        n_batch = n_data // batch_size + (n_data % batch_size > 0)
        ranking = []

        # Show progress bar for validation
        iterator = tqdm(range(n_batch), desc="Validating",
                      position=1, leave=False, dynamic_ncols=True, disable=None)

        for i in iterator:
            start = i * batch_size
            end = min(n_data, (i + 1) * batch_size)
            batch_idx = np.arange(start, end)
            subs, rels, objs = self.loader.get_batch(batch_idx, data='valid')

            # Forward pass in valid mode with no gradient tracking
            with torch.no_grad():
                scores = self.predict(model, subs, rels, 'valid')

            # Prepare filters for evaluation
            filters = []
            for j in range(len(subs)):
                filt = self.loader.val_filters[(subs[j], rels[j])]
                filt_1hot = np.zeros((self.n_ent,))
                filt_1hot[np.array(filt)] = 1
                filters.append(filt_1hot)

            filters = np.array(filters)
            ids = self.loader.eval_entities
            ranks = cal_ranks(scores[:, ids], objs[:, ids], filters[:, ids])
            ranking += ranks

        ranking = np.array(ranking)
        v_mrr, v_h1, v_h10 = cal_performance(ranking)

        if not test:
            return v_mrr, None, f'[VALID] MRR:{v_mrr:.5f} H@1:{v_h1:.5f} H@10:{v_h10:.5f}\n'

        if set(map(tuple, self.loader.ind_valid)).intersection(map(tuple, self.loader.ind_test)):
            raise ValueError('Overlapping validation and test splits cannot measure held-out performance')

        # Testing phase
        n_data = self.n_test
        n_batch = n_data // batch_size + (n_data % batch_size > 0)
        ranking = []

        # Show progress bar for testing
        iterator = tqdm(range(n_batch), desc="Testing",
                      position=1, leave=False, dynamic_ncols=True, disable=None)

        for i in iterator:
            start = i * batch_size
            end = min(n_data, (i + 1) * batch_size)
            batch_idx = np.arange(start, end)
            subs, rels, objs = self.loader.get_batch(batch_idx, data='test')

            # Forward pass in test mode with no gradient tracking
            with torch.no_grad():
                scores = self.predict(model, subs, rels, 'test')

            # Prepare filters for evaluation
            filters = []
            for j in range(len(subs)):
                filt = self.loader.tst_filters[(subs[j], rels[j])]
                filt_1hot = np.zeros((self.n_ent,))
                filt_1hot[np.array(filt)] = 1
                filters.append(filt_1hot)

            filters = np.array(filters)
            ids = self.loader.eval_entities
            ranks = cal_ranks(scores[:, ids], objs[:, ids], filters[:, ids])
            ranking += ranks

        ranking = np.array(ranking)
        t_mrr, t_h1, t_h10 = cal_performance(ranking)
        i_time = time.time() - i_time

        out_str = '[VALID] MRR:%.4f H@1:%.4f H@10:%.4f\t [TEST] MRR:%.4f H@1:%.4f H@10:%.4f \t[TIME] train:%.4f inference:%.4f\n' % (
            v_mrr, v_h1, v_h10, t_mrr, t_h1, t_h10, self.t_time, i_time)

        return v_mrr, t_mrr, out_str