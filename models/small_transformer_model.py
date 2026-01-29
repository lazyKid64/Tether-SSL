import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SmallScaleTransformer(nn.Module):
    def __init__(self,
                 n_samples=100,
                 raw_dim=512,
                 n_categories=2,
                 hidden_dim=128,
                 n_layers=2,
                 n_heads=4,
                 dropout=0.1,
                 pe_dim=4,
                 use_learned_pe=True,
                 debug_mode=False):
        super().__init__()
        self.n_categories = n_categories
        self.unknown_label_id = n_categories   # query/unlabeled 全部用这个 id
        self.pe_dim = pe_dim
        self.debug_mode = debug_mode

        # input projection
        self.input_projection = nn.Linear(raw_dim, hidden_dim)
        # label embedding
        self.label_embedding = nn.Embedding(n_categories + 1, hidden_dim)  

        # transformer
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=n_heads,
                                                   dim_feedforward=hidden_dim*4,
                                                   dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.final_norm = nn.LayerNorm(hidden_dim)

        # heads
        self.feature_head = nn.Linear(hidden_dim, pe_dim)

        self.project1 = nn.Linear(hidden_dim, pe_dim)
        self.project2 = nn.Linear(pe_dim, hidden_dim)
        # self.feature_head = nn.Linear(hidden_dim, pe_dim)
        # self.feature_head = nn.Linear(hidden_dim, pe_dim)
        self.classification_head = nn.Linear(pe_dim, n_categories)

    def _build_label_ids(self, B, N, labels, labeled_indices, context_indices, query_indices):
        """构造 label_ids：context=真实标签, query/unlabeled=unknown"""
        device = labels.device
        label_ids = torch.full((B, N), self.unknown_label_id, device=device, dtype=torch.long)
        for b in range(B):
            ctx = labeled_indices[b][context_indices[b]]
            label_ids[b, ctx] = labels[b, ctx]   # context 填真实标签
        return label_ids

    def forward(self, raw_data, labels, labeled_indices, context_indices, query_indices):
        """
        raw_data: [B,N,D]
        labels: [B,N]
        labeled_indices/context_indices/query_indices: indices
        """
        B, N, D = raw_data.shape

        # 1. 构造 label_ids
        label_ids = self._build_label_ids(B, N, labels, labeled_indices, context_indices, query_indices)

        # 2. 投影 + 标签嵌入
        x = self.input_projection(raw_data) + self.label_embedding(label_ids)

        # 3. transformer
        x = self.transformer(x)
        x = self.final_norm(x)

        # 4. 输出
        pe_features = self.feature_head(x)              # [B,N,pe_dim]
        logits = self.classification_head(pe_features)  # [B,N,n_categories]
        return logits, pe_features

    def train_step(self, pe_features, labels, labeled_indices, context_indices, query_indices):
        """
        pe_features: [B,N,pe_dim] (forward输出的 feature_head)
        loss 只在 query 上算
        """
        B, N, D = pe_features.shape
        logits = self.classification_head(pe_features)  # [B,N,n_categories]

        losses, accs = [], []
        for b in range(B):
            qry = labeled_indices[b][query_indices[b]]
            if len(qry) == 0: continue
            q_logits = logits[b, qry]          # [n_query,n_categories]
            q_labels = labels[b, qry]          # [n_query]

            loss = F.cross_entropy(q_logits, q_labels)
            losses.append(loss)

            pred = q_logits.argmax(-1)
            acc = (pred == q_labels).float().mean()
            accs.append(acc)

        icl_loss = torch.stack(losses).mean() if losses else torch.tensor(0.0, device=pe_features.device)
        icl_acc = torch.stack(accs).mean() if accs else torch.tensor(0.0, device=pe_features.device)
        return icl_loss, 0,icl_loss, icl_acc,0


def create_small_transformer(n_samples=100, pe_dim=4, n_categories=2, raw_dim=None, **kwargs):
    return SmallScaleTransformer(n_samples=n_samples, pe_dim=pe_dim,
                                 n_categories=n_categories, raw_dim=raw_dim, **kwargs)
