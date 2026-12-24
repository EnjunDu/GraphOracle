import torch
import torch.nn as nn
import torch.nn.functional as F


class RelationGraphEncoder(nn.Module):
    """Relation graph encoder with multi-head attention causal message passing"""

    def __init__(self, n_relations, hidden_dim, num_layers=2, num_heads=8):
        super().__init__()
        self.n_relations = n_relations
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads

        # Default relation embedding layer
        self.register_buffer('indicator', torch.ones(hidden_dim), persistent=False)
        self.dependency = nn.Sequential(nn.Linear(9, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(num_layers))

        # Multi-head attention causal message passing layers
        self.layers = nn.ModuleList([
            MultiHeadCausalRelationLayer(hidden_dim, num_heads) for _ in range(num_layers)
        ])

    def forward(self, q_rel, edge_index):
        # Dynamically initialize embeddings based on query relation q_rel
        # Create a zero matrix of the same shape as the embedding matrix
        embeddings = self.indicator.new_zeros(len(q_rel), self.n_relations, 1)

        # Set the position corresponding to query relation q_rel to 1
        embeddings.scatter_(1, q_rel[:, None, None], 1.0)

        # Use this custom embedding matrix as weights
        h = embeddings * self.indicator

        # Perform causal graph aggregation
        edges, distances, features, _ = edge_index
        order = distances.to(q_rel.device)[q_rel]
        src, dst = edges.to(q_rel.device)
        adjacent = torch.zeros(self.n_relations, self.n_relations, dtype=torch.bool, device=q_rel.device)
        adjacent[dst, src] = True
        causal = adjacent & (order[:, :, None] > order[:, None, :])
        causal.diagonal(dim1=1, dim2=2).fill_(True)
        if self.n_relations >= 96 and edges.size(1) * self.hidden_dim < 3 * self.n_relations ** 2:
            batch, target, source = causal.nonzero(as_tuple=True)
            causal = (batch * self.n_relations + target, batch * self.n_relations + source)
        h = h + self.dependency(features.to(q_rel.device)[q_rel])
        for layer, norm in zip(self.layers, self.norms):
            h = h + norm(layer(h, causal))
        return h


class MultiHeadCausalRelationLayer(nn.Module):
    """
    Multi-head attention causal message passing for relation graphs
    
    Implements equation (3) from the paper:
    h^ℓ_rv|rq = σ((1/H) * ∑^H_h=1 W^h_O [W^h_1 * ∑_ru∈Npast(rv) α^h_rurv * h^(ℓ-1)_ru|rq + W^h_2 * α^h_rv,rv * h^(ℓ-1)_rv|rq])
    """
    
    def __init__(self, hidden_dim, num_heads=8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        # Parameter matrices for each head
        self.W1 = nn.Parameter(torch.empty(num_heads, hidden_dim, hidden_dim))
        self.W2 = nn.Parameter(torch.empty(num_heads, hidden_dim, hidden_dim))
        self.WO = nn.Parameter(torch.empty(num_heads, hidden_dim, hidden_dim))
        
        # Attention projection matrix (shared across heads)
        self.W_attn = nn.Linear(hidden_dim, hidden_dim, bias=False)
        
        # Attention vectors for each head
        self.a = nn.Parameter(torch.empty(num_heads, 2 * hidden_dim))
        
        # Activation function
        self.act = nn.ReLU()
        
        # Initialize parameters
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W_attn.weight)
        for head in range(self.num_heads):
            nn.init.xavier_uniform_(self.W1[head])
            nn.init.xavier_uniform_(self.W2[head])
            nn.init.xavier_uniform_(self.WO[head])
        nn.init.xavier_normal_(self.a)
    
    def sparse_forward(self, h, target, source):
        states = h.flatten(0, 1)
        left, right = self.a.chunk(2, dim=1)
        projected = self.W_attn(states)
        logits = F.leaky_relu(F.linear(projected, left)[source] + F.linear(projected, right)[target])
        index = target[:, None].expand_as(logits)
        maxima = h.new_full((len(states), self.num_heads), -torch.inf)
        maxima.scatter_reduce_(0, index, logits.detach(), reduce='amax')
        weights = (logits - maxima[target]).exp()
        totals = torch.zeros_like(maxima).index_add_(0, target, weights)
        weights = weights / totals[target]
        self_messages = weights[target == source, :, None] * states[:, None, :]
        messages = weights[:, :, None] * states[source, None, :]
        aggregated = torch.zeros_like(self_messages).index_add_(0, target, messages)
        combined = (aggregated - self_messages).transpose(0, 1) @ self.W1
        combined = combined + self_messages.transpose(0, 1) @ self.W2
        return self.act((combined @ self.WO).mean(dim=0).view_as(h))

    def forward(self, h, edge_index):
        """
        Forward pass implementing the multi-head attention aggregation
        
        Args:
            h: Relation embeddings [num_relations, hidden_dim]
            edge_index: Edge indices [2, num_edges]
            
        Returns:
            Updated relation embeddings [num_relations, hidden_dim]
        """
        if isinstance(edge_index, tuple):
            return self.sparse_forward(h, *edge_index)
        if edge_index.size(1) == 0:
            return h
            
        device = h.device
        edge_index = edge_index.to(device)
        mask = edge_index[:, None]  # Source and target nodes
        
        # Project node features for attention computation
        h_attn = self.W_attn(h)  # [num_relations, hidden_dim]
        
        # Initialize results tensor to accumulate outputs from each head
        results = []
        # Process each attention head
        chunk_size = max(1, 4_000_000 // (self.num_heads * h.size(1) ** 2))
        for states, projected, adjacent in zip(h.split(chunk_size), h_attn.split(chunk_size), mask.split(chunk_size)):
            # 1. Compute attention weights according to equation (4)
            # Concatenate features for each edge
            left, right = self.a.chunk(2, dim=1)
            edge_features = F.linear(projected, left).transpose(1, 2)  # [num_edges, 2*hidden_dim]

            # Compute attention scores using the attention vector
            target = F.linear(projected, right).transpose(1, 2)
            attn_scores = F.leaky_relu(edge_features.unsqueeze(-2) + target.unsqueeze(-1))  # [num_edges]

            # Normalize using softmax grouped by target node
            attn_weights = attn_scores.masked_fill(~adjacent, -torch.inf).softmax(-1)  # [num_edges]

            # 2. Aggregate messages from neighbors
            # Multiply source node features by attention weights
            weighted_msgs = attn_weights @ states[:, None]  # [num_edges, hidden_dim]

            # Sum messages for each target node
            self_weights = attn_weights.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)
            self_messages = self_weights * states[:, None]
            aggregated_msgs = weighted_msgs - self_messages  # [num_relations, hidden_dim]

            # 3. Apply W1 transformation to aggregated messages
            term1 = aggregated_msgs @ self.W1  # [num_relations, hidden_dim]

            # 4. Self-loop term: W2 * α_rv,rv * h_rv
            # Find self-loops
            # Initialize self term
            # Apply self-attention where self-loops exist
            term2 = self_messages @ self.W2

            # 5. Combine terms and apply output projection
            combined = term1 + term2
            head_output = combined @ self.WO  # [num_relations, hidden_dim]

            # Accumulate result
            results.append(head_output.sum(dim=1))

        # Average over heads (1/H term in equation)
        results = torch.cat(results) / self.num_heads
        
        # Apply activation function
        return self.act(results)


class GNNLayer(torch.nn.Module):
    def __init__(self, in_dim, out_dim, attn_dim, n_rel, act=lambda x: x, gated=False):
        super(GNNLayer, self).__init__()
        self.n_rel = n_rel
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.attn_dim = attn_dim
        self.act = act
        if gated:
            self.modulation = nn.Linear(in_dim, in_dim)
            self.norm = nn.LayerNorm(in_dim)

        self.Ws_attn = nn.Linear(in_dim, attn_dim, bias=False)
        self.Wr_attn = nn.Linear(in_dim, attn_dim, bias=False)
        self.Wqr_attn = nn.Linear(in_dim, attn_dim)
        self.w_alpha = nn.Linear(attn_dim, 1)

        self.W_h = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, q_sub, q_rel, hidden, edges, n_node, old_nodes_new_idx, rel_emb):
        # edges:  [batch_idx, head, rela, tail, old_idx, new_idx]
        sub = edges[:, 4]
        rel = edges[:, 2]
        obj = edges[:, 5]

        hs = hidden[sub]
        hr = rel_emb[edges[:, 0], rel]  # 使用关系编码器的输出

        r_idx = edges[:, 0]
        h_qr = rel_emb[torch.arange(len(q_rel), device=q_rel.device), q_rel]

        message = hs + hr
        if hasattr(self, 'modulation'):
            gate = self.modulation(rel_emb).tanh()
            message = hs * gate[edges[:, 0], rel] + hr

        alpha = torch.sigmoid(self.w_alpha(nn.ReLU()(self.Ws_attn(hs) + self.Wr_attn(hr) + self.Wqr_attn(h_qr)[r_idx])))
        message = alpha * message

        message_agg = message.new_zeros(n_node, self.in_dim).index_add_(0, obj, message)

        if hasattr(self, 'norm'):
            message_agg = self.norm(message_agg.asinh())
        hidden_new = self.act(self.W_h(message_agg))

        return hidden_new


class EndpointScorer(nn.Module):
    def __init__(self, hidden_dim, cardinality=False, neighbor_context=False):
        super().__init__()
        self.cardinality = cardinality
        width = 21 if cardinality else 12
        if neighbor_context:
            self.neighbor = nn.Sequential(nn.Linear(width, 12), nn.SiLU())
            width += 12
        self.profile = nn.Sequential(nn.Linear(14, 32), nn.SiLU(), nn.Linear(32, 12))
        self.head = nn.Sequential(nn.Linear(width, 24), nn.SiLU(), nn.Linear(24, 12))
        self.tail = nn.Sequential(nn.Linear(width, 24), nn.SiLU(), nn.Linear(24, 12))
        self.start = nn.Linear(width, hidden_dim, bias=False)

    def degrees(self, incidence, indicator, inverse):
        basis = torch.cat((indicator, inverse), dim=0).to(incidence.dtype)
        logs = torch.sparse.mm(incidence, basis.T)
        counts = logs.expm1().round()
        active = (counts > 0).sum(0).clamp_min(1)
        average = torch.log1p(counts.sum(0) / active)
        single = (counts == 1).sum(0) / active
        maximum = logs.amax(0)
        statistics = torch.stack((average, single, maximum), -1)
        statistics = torch.cat(statistics.chunk(2), -1)
        degree = torch.sparse.sum(incidence, dim=1).to_dense().log1p()
        return torch.cat((torch.stack(logs.chunk(2, 1), -1),
                          degree[:, None, None].expand(-1, len(indicator), 1),
                          statistics.unsqueeze(0).expand(len(degree), -1, -1)), -1)

    def forward(self, features, incidence, subs, unique, mapping, transition=None):
        same = torch.arange(features.size(1), device=unique.device)[None, :] == unique[:, None]
        confidence = torch.log1p(64 * features[..., [1, 3, 4, 7]])
        descriptor = torch.cat((features, confidence, same.unsqueeze(-1)), -1)
        projection = self.profile(descriptor).transpose(0, 1).flatten(1)
        profiles = torch.sparse.mm(incidence, projection).asinh().view(-1, len(unique), 12)
        if self.cardinality:
            profiles = torch.cat((profiles, self.degrees(incidence, same, features[..., 8])), -1)
        if transition is not None:
            values = self.neighbor(profiles)
            neighbors = torch.sparse.mm(transition, values.flatten(1)).view_as(values)
            profiles = torch.cat((profiles, neighbors.asinh()), -1)
        source = profiles[subs, mapping]
        target = self.tail(profiles).transpose(0, 1)
        query = self.head(source)
        scores = torch.bmm(target[mapping], query.unsqueeze(-1)).squeeze(-1)
        return self.start(source), scores / 4


class WalkScorer(nn.Module):
    def __init__(self, nonbacktracking=False):
        super().__init__()
        self.nonbacktracking = nonbacktracking
        self.encoder = nn.Sequential(nn.Linear(21 if nonbacktracking else 12, 12), nn.SiLU())
        self.weight = nn.Sequential(nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 12))

    def forward(self, transition, degree, subs, features, mapping, n_rel, unique):
        state = degree.new_zeros(len(degree), len(subs))
        state[subs, torch.arange(len(subs), device=subs.device)] = 1
        path = []
        scale = 1000 * degree.rsqrt()[:, None]
        if self.nonbacktracking:
            dst, src = transition.indices()
            reverse = (src * len(degree) + dst).argsort()
            incoming = state.index_select(0, src) / degree[src, None]
            remaining = (degree[src, None] - 1).clamp_min(1)
        for _ in range(10):
            state = torch.sparse.mm(transition, state)
            path.append(torch.log1p(state * scale))
        if self.nonbacktracking:
            mass = torch.zeros_like(state).index_add_(0, dst, incoming)
            for _ in range(9):
                incoming = (mass.index_select(0, src) - incoming.index_select(0, reverse)).clamp_min_(0) / remaining
                path.append(torch.log1p(mass.zero_().index_add_(0, dst, incoming) * scale))
        path.extend((degree.log()[:, None].expand_as(state), path[0].sign()))
        channel = self.encoder(torch.stack(path, -1).transpose(0, 1))
        reverse = (unique + n_rel) % (2 * n_rel)
        profile = features[torch.arange(len(unique), device=subs.device), reverse][:, [0, 1, 6, 7]]
        context = torch.cat((profile[mapping], degree[subs].log()[:, None]), 1)
        return torch.bmm(channel, self.weight(context).unsqueeze(-1)).squeeze(-1)


class RED_GNN_induc(torch.nn.Module):
    def __init__(self, params, loader):
        super(RED_GNN_induc, self).__init__()
        self.architecture = {key: getattr(params, key) for key in
                             ('n_layer', 'hidden_dim', 'attn_dim', 'act', 'num_layers', 'num_heads', 'dropout')}
        self.num_negatives = getattr(params, 'num_negatives', 64)
        self.entity_context = getattr(params, 'entity_context', False)
        self.context_updates = self.entity_context and getattr(params, 'context_updates', False)
        self.gated = getattr(params, 'gated', False)
        self.architecture.update(entity_context=self.entity_context, context_updates=self.context_updates, gated=self.gated)
        self.n_layer = params.n_layer
        self.hidden_dim = params.hidden_dim
        self.attn_dim = params.attn_dim
        self.n_rel = params.n_rel
        self.loader = loader
        acts = {'relu': nn.ReLU(), 'tanh': torch.tanh, 'idd': lambda x: x}
        act = acts[params.act]

        # Relation encoder with multi-head attention (now with num_heads=1)
        self.relation_encoder = RelationGraphEncoder(
            n_relations=loader.total_relations,
            hidden_dim=params.hidden_dim,
            num_layers=params.num_layers,
            num_heads=getattr(params, 'num_heads', 8)  # Set to 1 as requested
        )

        self.gnn_layers = []
        for i in range(self.n_layer):
            self.gnn_layers.append(GNNLayer(self.hidden_dim, self.hidden_dim, self.attn_dim, self.n_rel, act=act, gated=self.gated))
        self.gnn_layers = nn.ModuleList(self.gnn_layers)

        self.dropout = nn.Dropout(params.dropout)
        self.W_final = nn.Linear(self.hidden_dim * self.n_layer, 1, bias=False)  # get score
        self.gate = nn.GRU(self.hidden_dim, self.hidden_dim)
        self.role_score = nn.Sequential(nn.Linear(9, 16), nn.SiLU(), nn.Linear(16, 1, bias=False))
        if self.entity_context:
            self.role_projection = nn.Sequential(nn.Linear(9, 16), nn.SiLU(), nn.Linear(16, 8, bias=False))
            self.fusion = nn.Sequential(nn.Linear(8 + self.hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1))
            if self.context_updates:
                self.endpoint = nn.Linear(8, self.hidden_dim, bias=False)
        self.pair_context = getattr(params, 'pair_context', False)
        self.architecture['pair_context'] = self.pair_context
        if self.pair_context:
            self.architecture['cardinality'] = getattr(params, 'cardinality', False)
            self.architecture['neighbor_context'] = getattr(params, 'neighbor_context', False)
            self.pair_scorer = EndpointScorer(self.hidden_dim, self.architecture['cardinality'],
                                              self.architecture['neighbor_context'])
        self.walk_context = getattr(params, 'walk_context', False)
        self.architecture['walk_context'] = self.walk_context
        if self.walk_context:
            self.architecture['nonbacktracking'] = getattr(params, 'nonbacktracking', False)
            self.walk_scorer = WalkScorer(self.architecture['nonbacktracking'])
        self.reset_cache()

    def set_graph(self, loader):
        self.loader = loader
        self.n_rel = loader.n_rel
        self.relation_encoder.n_relations = loader.total_relations
        self.reset_cache()

    def reset_cache(self):
        self._encoded = {}

    def encode_relations(self, unique, graph):
        if self.training or torch.is_grad_enabled():
            return self.relation_encoder(unique, graph)
        keys = unique.tolist()
        cache = self._encoded.setdefault((id(graph), unique.device), {})
        missing = [r for r in keys if r not in cache]
        if missing:
            encoded = self.relation_encoder(unique.new_tensor(missing), graph)
            cache.update(zip(missing, encoded.unbind()))
        return torch.stack([cache[r] for r in keys])
        
    def forward(self, subs, rels, mode='train'):
        # Set loader's mode to get corresponding relation graph
        relation_edges = self.loader.set_mode(mode, self.W_final.weight.device)

        n = len(subs)

        device = self.W_final.weight.device
        q_sub = torch.as_tensor(subs, dtype=torch.long, device=device)
        q_rel = torch.as_tensor(rels, dtype=torch.long, device=device)

        # Pass the mode-specific relation edges
        unique, mapping = q_rel.unique(return_inverse=True)
        rel_emb = self.encode_relations(unique, relation_edges)[mapping]

        features, incidence = relation_edges[2:]
        query_features = features[unique]
        if self.entity_context:
            values = self.role_projection(query_features).transpose(0, 1).flatten(1)
            roles = torch.sparse.mm(incidence, values).asinh().view(-1, len(unique), 8)
        nodes = torch.stack((torch.arange(n, device=device), q_sub), 1)
        hidden = rel_emb.new_ones(n, self.hidden_dim)
        if self.pair_context:
            transition = self.loader.walk_graph(mode, device)[0] if self.architecture['neighbor_context'] else None
            initial, prior = self.pair_scorer(query_features, incidence, q_sub, unique, mapping, transition)
            hidden = hidden + initial
        h0 = hidden.unsqueeze(0)
        history = []

        for i in range(self.n_layer):
            # Get neighbors using the current mode
            nodes, edges, old_nodes_new_idx = self.loader.get_neighbors(nodes, mode=mode)

            hidden = self.gnn_layers[i](q_sub, q_rel, hidden, edges, nodes.size(0), old_nodes_new_idx, rel_emb)
            h0 = hidden.new_zeros(1, nodes.size(0), hidden.size(1)).index_copy_(1, old_nodes_new_idx, h0)
            if self.context_updates:
                context = roles[nodes[:, 1], mapping[nodes[:, 0]]]
                hidden = hidden + self.endpoint(context)
            hidden = self.dropout(hidden)
            hidden, h0 = self.gate(hidden.unsqueeze(0), h0)
            hidden = hidden.squeeze(0)
            history.append((hidden, old_nodes_new_idx))

        aligned = [hidden]
        positions = None
        for layer in range(self.n_layer - 1, 0, -1):
            indices = history[layer][1]
            positions = indices if positions is None else positions[indices]
            aligned.append(torch.zeros_like(hidden).index_copy_(0, positions, history[layer - 1][0]))
        scores = self.W_final(torch.cat(aligned[::-1], -1)).squeeze(-1)
        if self.entity_context:
            if not self.context_updates:
                context = roles[nodes[:, 1], mapping[nodes[:, 0]]]
            scores = scores + self.fusion(torch.cat((context, hidden), -1)).squeeze(-1)
        affinity = self.role_score(query_features).squeeze(-1)
        affinity = torch.sparse.mm(incidence, affinity.T).T
        scores_all = affinity.asinh()[mapping]
        if self.gated:
            scores = scores + scores_all[nodes[:, 0], nodes[:, 1]]
        scores_all[nodes[:, 0], nodes[:, 1]] = scores
        if self.pair_context:
            scores_all = scores_all + prior
        if self.walk_context:
            transition, degree = self.loader.walk_graph(mode, device)
            scores_all = scores_all + self.walk_scorer(transition, degree, q_sub, query_features, mapping, self.n_rel, unique)
        return scores_all