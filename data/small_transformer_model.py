import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import math
import copy
import numpy as np

class LayerScale(nn.Module):
    """Layer Scale - 稳定深层网络训练"""
    def __init__(self, dim: int, init_values: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return self.gamma * x

class EnhancedPositionalEncoding(nn.Module):
    """增强位置编码"""
    def __init__(self, d_model: int, max_len: int = 1000, learned: bool = True):
        super().__init__()
        self.learned = learned
        
        if learned:
            self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        # d
        # 固定的正弦位置编码作为备选
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('sinusoidal_pe', pe.unsqueeze(0))
    
    def forward(self, x):
        seq_len = x.size(1)
        if self.learned:
            pos_enc = self.pos_emb[:, :seq_len, :]
        else:
            pos_enc = self.sinusoidal_pe[:, :seq_len, :]
        return x + pos_enc

class EnhancedTransformerBlock(nn.Module):
    """增强Transformer块"""
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1, 
                 layer_scale_init: float = 1e-5):
        super().__init__()
        
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.layer_scale1 = LayerScale(d_model, layer_scale_init)
        self.layer_scale2 = LayerScale(d_model, layer_scale_init)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        # Pre-norm结构
        normed_x = self.norm1(x)
        attn_out, _ = self.self_attn(normed_x, normed_x, normed_x, attn_mask=mask)
        x = x + self.layer_scale1(self.dropout(attn_out))
        
        normed_x = self.norm2(x)
        ff_out = self.feed_forward(normed_x)
        x = x + self.layer_scale2(ff_out)
        
        return x

class DummyModule(nn.Module):
    """兼容性虚拟模块"""
    def __init__(self):
        super().__init__()
        self.dummy_param = nn.Parameter(torch.zeros(1))
    
    def forward(self, x):
        return x

class SmallScaleTransformer(nn.Module):
    """
    🔧 专注性能的CONCAT版本SmallScaleTransformer
    目标：让不同context size的性能差异最大化
    """
    def __init__(self,
                 n_samples=100,
                 raw_dim=3,
                 # ICL参数 (保持兼容)
                 n_layer_icl=2, kernel='linear', n_categories=2, pe_dim=4,
                 # 损失权重
                 lap_weight=0.0, pe_weight=0.0, icl_weight=1.0,
                 # Transformer参数
                 hidden_dim=256, n_layers=4, n_heads=8, dropout=0.1,
                 # 其他兼容参数
                 device=None, use_ff=False, icl_type=0, use_cf=False,
                 lap_n_layer=4, lap_n_head=2, lap_var=0.1,
                 pe_n_layer=6, pe_n_head=4, pe_var=0.1,
                 # 新增参数
                 max_context_size=50,
                 use_learned_pe=False,
                 temperature=1.0,
                 auto_init_projection=True,
                 # 增强参数
                 use_contrastive_loss=False,
                 contrastive_weight=0.1,
                 label_smoothing=0.1,
                 layer_scale_init=1e-5,
                 # 🎯 性能优化参数
                 debug_mode=False,
                 **kwargs):
        super().__init__()
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else device
        self.n_samples = n_samples
        self.raw_dim = raw_dim
        self.pe_dim = pe_dim
        self.n_categories = n_categories
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.max_context_size = max_context_size
        self.use_learned_pe = use_learned_pe
        self.temperature = temperature
        self.auto_init_projection = auto_init_projection
        self.debug_mode = debug_mode
        
        # 🔧 强制使用CONCAT模式以获得最佳性能
        self.feature_combination = 'concat'
        self.actual_transformer_dim = hidden_dim * 2
        
        # 兼容性设置
        self.model_dim = 100
        self.classifier_type = 'both'
        
        # 权重参数
        self.lap_weight = lap_weight
        self.pe_weight = pe_weight
        self.icl_weight = icl_weight
        
        # 增强参数
        self.use_contrastive_loss = use_contrastive_loss
        self.contrastive_weight = contrastive_weight
        self.label_smoothing = label_smoothing
        
        if debug_mode:
            print(f"🎯 性能优化模式: 使用CONCAT - transformer维度 = {self.actual_transformer_dim}")
        
        # =================== 核心组件 ===================
        
        # 输入投影层 - 🔧 修复：不自动初始化，避免维度冲突
        if auto_init_projection and raw_dim > 0:
            if debug_mode:
                print(f"🔧 初始化输入投影层: {raw_dim} -> {hidden_dim}")
            self.input_projection = nn.Linear(raw_dim, hidden_dim)
            self._hidden_dim = hidden_dim
        else:
            # 🔧 关键修复：延迟初始化，让_ensure_input_projection处理实际维度
            self.input_projection = None
            self._hidden_dim = hidden_dim
            if debug_mode:
                print(f"⏳ 输入投影层将根据实际输入维度延迟初始化")
        
        # 🔧 标签嵌入（包含未知标签）
        self.unknown_label_id = n_categories
        self.label_embedding = nn.Embedding(n_categories + 1, hidden_dim)
        
        # 🎯 CONCAT专用投影层 - 关键性能组件
        self.feature_projection = nn.Linear(hidden_dim * 2, self.actual_transformer_dim)
        
        # 上下文指示符嵌入
        self.context_indicator = nn.Embedding(2, self.actual_transformer_dim)
        
        # 增强位置编码
        self.pos_encoding = EnhancedPositionalEncoding(
            self.actual_transformer_dim, max_len=n_samples, learned=use_learned_pe
        )
        
        # Transformer层
        self.transformer_layers = nn.ModuleList([
            EnhancedTransformerBlock(
                self.actual_transformer_dim, n_heads, self.actual_transformer_dim * 4, 
                dropout, layer_scale_init
            ) for _ in range(n_layers)
        ])
        
        # 最终层标准化
        self.final_norm = nn.LayerNorm(self.actual_transformer_dim)
        
        # =================== 分类头 ===================
        
        # 🎯 增强分类头 - 更好地利用CONCAT特征
        self.classification_head = nn.Sequential(
            nn.Linear(self.actual_transformer_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_categories)
        )
        
        # 特征输出头
        self.feature_head = nn.Linear(self.actual_transformer_dim, pe_dim)
        
        # =================== 兼容性组件 ===================
        
        # 虚拟模块保持接口兼容
        self.lap_model = DummyModule()
        self.pe_model = DummyModule()
        
        # 虚拟ICL分类器
        class DummyICL:
            def __init__(self, parent_model):
                self.parent = parent_model
            
            def train_step(self, pe_features, labels, labeled_indices, context_indices, query_indices, **kwargs):
                return self.parent._icl_train_step(pe_features, labels, labeled_indices, context_indices, query_indices, **kwargs)
        
        self.icl_tf = DummyICL(self)
        
        # 参数初始化
        self._init_weights()
        
        if debug_mode:
            print(f"🎉 性能优化版SmallScaleTransformer初始化完成")
    
    def _init_weights(self):
        """改进的权重初始化"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)
    
    def _ensure_input_projection(self, input_dim, device):
        """确保输入投影层已正确初始化 - 修复维度不匹配问题"""
        if self.input_projection is None:
            if self.debug_mode:
                print(f"🔧 延迟初始化输入投影层: {input_dim} -> {self._hidden_dim}")
            self.input_projection = nn.Linear(input_dim, self._hidden_dim).to(device)
            self.raw_dim = input_dim
            nn.init.xavier_uniform_(self.input_projection.weight)
            if self.input_projection.bias is not None:
                nn.init.zeros_(self.input_projection.bias)
        elif self.input_projection.in_features != input_dim:
            if self.debug_mode:
                print(f"⚠️ 修复维度不匹配: 期望{self.input_projection.in_features}, 实际{input_dim}")
                print(f"🔧 重新创建投影层: {input_dim} -> {self._hidden_dim}")
            
            # 🔧 关键修复：重新创建正确维度的投影层
            old_device = next(self.input_projection.parameters()).device
            self.input_projection = nn.Linear(input_dim, self._hidden_dim).to(old_device)
            self.raw_dim = input_dim
            nn.init.xavier_uniform_(self.input_projection.weight)
            if self.input_projection.bias is not None:
                nn.init.zeros_(self.input_projection.bias)
            
            if self.debug_mode:
                print(f"✅ 投影层已修复: {self.input_projection.in_features} -> {self.input_projection.out_features}")
    
    def _combine_features_and_labels(self, features, label_embeddings):
        """
        🎯 CONCAT方式结合特征 - 性能关键
        """
        # 拼接image features和label embeddings
        combined = torch.cat([features, label_embeddings], dim=-1)  # [B, seq_len, 2*hidden_dim]
        
        # 投影到transformer维度
        combined = self.feature_projection(combined)  # [B, seq_len, actual_transformer_dim]
        
        return combined
    
    def _create_icl_attention_mask(self, context_sizes, query_sizes, device):
        """
        🔧 创建严格的ICL attention mask
        """
        batch_size = len(context_sizes)
        max_seq_len = max(c + q for c, q in zip(context_sizes, query_sizes))
        
        attention_mask = torch.zeros(batch_size, max_seq_len, max_seq_len, 
                                   dtype=torch.bool, device=device)
        
        for b in range(batch_size):
            context_size = context_sizes[b]
            query_size = query_sizes[b]
            total_size = context_size + query_size
            
            if total_size == 0:
                continue
            
            # Context部分：可以attend到所有位置
            if context_size > 0:
                attention_mask[b, :context_size, :total_size] = True
            
            # Query部分：只能attend到context + 自己
            for q_idx in range(query_size):
                q_pos = context_size + q_idx
                if q_pos < max_seq_len:
                    attention_mask[b, q_pos, :context_size] = True
                    attention_mask[b, q_pos, q_pos] = True
        
        return attention_mask
    
    def _create_context_query_sequence(self, raw_data, labels, labeled_indices, context_indices, query_indices):
        """创建context-query序列（性能优化版）"""
        B, n_samples, input_dim = raw_data.shape
        device = raw_data.device
        
        if self.debug_mode:
            print(f"\n🎯 性能分析: 创建序列")
            print(f"   输入形状: {raw_data.shape}")
        
        # 确保输入投影层已初始化
        self._ensure_input_projection(input_dim, device)
        
        # 投影原始数据
        raw_features = self.input_projection(raw_data)  # [B, n_samples, hidden_dim]
        
        batch_sequences = []
        batch_context_masks = []
        batch_labels = []
        actual_context_sizes = []
        actual_query_sizes = []
        
        for b in range(B):
            labeled_idx = labeled_indices[b]
            context_idx = context_indices[b]
            query_idx = query_indices[b]
            
            # 过滤有效的索引
            valid_context_mask = context_idx < len(labeled_idx)
            valid_query_mask = query_idx < len(labeled_idx)
            
            valid_context_idx = context_idx[valid_context_mask]
            valid_query_idx = query_idx[valid_query_mask]
            
            actual_context_size = len(valid_context_idx)
            actual_query_size = len(valid_query_idx)
            
            if self.debug_mode and b < 2:
                print(f"   Batch {b}: Context={actual_context_size}, Query={actual_query_size}")
            
            if actual_context_size == 0 or actual_query_size == 0:
                if self.debug_mode:
                    print(f"     ⚠️ 警告: Batch {b} context或query为空!")
                seq_len = max(1, actual_context_size + actual_query_size)
                sequence = torch.zeros(seq_len, self.actual_transformer_dim, device=device)
                context_mask = torch.zeros(seq_len, device=device, dtype=torch.bool)
                batch_labels_b = torch.zeros(seq_len, device=device, dtype=torch.long)
            else:
                # 获取context和query的实际索引
                context_sample_idx = labeled_idx[valid_context_idx]
                query_sample_idx = labeled_idx[valid_query_idx]
                
                # 提取特征和标签
                context_features = raw_features[b, context_sample_idx]  # [n_context, hidden_dim]
                query_features = raw_features[b, query_sample_idx]      # [n_query, hidden_dim]
                
                context_labels = labels[b, context_sample_idx]  # [n_context]
                query_labels = labels[b, query_sample_idx]      # [n_query]
                
                # 🎯 关键：Context使用真实标签，Query使用未知标签
                
                # Context样本：使用真实标签
                context_label_emb = self.label_embedding(context_labels.long())  # [n_context, hidden_dim]
                context_enhanced = self._combine_features_and_labels(
                    context_features.unsqueeze(0), 
                    context_label_emb.unsqueeze(0)
                ).squeeze(0)  # [n_context, actual_transformer_dim]
                
                # Query样本：使用未知标签
                query_unknown_labels = torch.full((actual_query_size,), self.unknown_label_id, 
                                                 device=device, dtype=torch.long)
                query_label_emb = self.label_embedding(query_unknown_labels)  # [n_query, hidden_dim]
                query_enhanced = self._combine_features_and_labels(
                    query_features.unsqueeze(0), 
                    query_label_emb.unsqueeze(0)
                ).squeeze(0)  # [n_query, actual_transformer_dim]
                
                if self.debug_mode and b < 2:
                    print(f"     Context标签: {context_labels.tolist()}")
                    print(f"     Query真实标签: {query_labels.tolist()[:3]}... (仅用于损失)")
                    print(f"     Query看到的标签: unknown({self.unknown_label_id}) × {actual_query_size}")
                
                # 拼接序列
                sequence = torch.cat([context_enhanced, query_enhanced], dim=0)
                
                # 创建context掩码
                context_mask = torch.cat([
                    torch.ones(actual_context_size, device=device, dtype=torch.bool),
                    torch.zeros(actual_query_size, device=device, dtype=torch.bool)
                ])
                
                # 创建标签序列（用于损失计算）
                batch_labels_b = torch.cat([context_labels, query_labels])
            
            batch_sequences.append(sequence)
            batch_context_masks.append(context_mask)
            batch_labels.append(batch_labels_b)
            actual_context_sizes.append(actual_context_size)
            actual_query_sizes.append(actual_query_size)
        
        # Padding到相同长度
        max_seq_len = max(seq.size(0) for seq in batch_sequences)
        
        padded_sequences = []
        padded_context_masks = []
        padded_labels = []
        
        for seq, mask, lbls in zip(batch_sequences, batch_context_masks, batch_labels):
            seq_len = seq.size(0)
            if seq_len < max_seq_len:
                pad_seq = torch.cat([seq, torch.zeros(max_seq_len - seq_len, self.actual_transformer_dim, device=device)])
                pad_mask = torch.cat([mask, torch.zeros(max_seq_len - seq_len, device=device, dtype=torch.bool)])
                pad_lbls = torch.cat([lbls, torch.zeros(max_seq_len - seq_len, device=device, dtype=torch.long)])
            else:
                pad_seq = seq
                pad_mask = mask
                pad_lbls = lbls
            
            padded_sequences.append(pad_seq)
            padded_context_masks.append(pad_mask)
            padded_labels.append(pad_lbls)
        
        sequences = torch.stack(padded_sequences)
        context_masks = torch.stack(padded_context_masks)
        label_sequences = torch.stack(padded_labels)
        
        # 创建ICL attention mask
        icl_attention_mask = self._create_icl_attention_mask(
            actual_context_sizes, actual_query_sizes, device
        )
        
        if self.debug_mode:
            print(f"   序列形状: {sequences.shape}")
            print(f"   Context sizes: {actual_context_sizes}")
            print(f"   Query sizes: {actual_query_sizes}")
            
            # 验证attention mask
            total_violations = 0
            for b in range(min(B, 2)):
                c_size = actual_context_sizes[b]
                q_size = actual_query_sizes[b]
                if c_size > 0 and q_size > 0:
                    mask = icl_attention_mask[b, :c_size + q_size, :c_size + q_size]
                    violations = 0
                    for i in range(c_size, c_size + q_size):
                        for j in range(c_size, c_size + q_size):
                            if i != j and mask[i, j]:
                                violations += 1
                    total_violations += violations
            
            if total_violations == 0:
                print(f"   ✅ Attention mask正确: Query不能看到其他query")
            else:
                print(f"   ❌ 发现{total_violations}个attention违反!")
        
        return sequences, context_masks, label_sequences, actual_context_sizes, actual_query_sizes, icl_attention_mask
    
    def forward(self, raw_data, return_features=False, **kwargs):
        """完全兼容的前向传播方法 - 修复维度不匹配"""
        B, n, input_dim = raw_data.shape
        
        noise_level = 0
        raw_data = raw_data + torch.rand_like(raw_data) * noise_level
        if self.debug_mode:
            print(f"🔍 Forward输入: {raw_data.shape}, 期望维度: {getattr(self.input_projection, 'in_features', 'None')}")
        
        # 🔧 关键修复：强制重建投影层如果维度不匹配
        if self.input_projection is not None and self.input_projection.in_features != input_dim:
            if self.debug_mode:
                print(f"🚨 检测到维度不匹配!")
                print(f"   投影层期望: {self.input_projection.in_features}")
                print(f"   实际输入: {input_dim}")
                print(f"🔧 强制重建投影层...")
            
            # 保存设备信息
            device = raw_data.device
            
            # 重建投影层
            self.input_projection = nn.Linear(input_dim, self._hidden_dim).to(device)
            nn.init.xavier_uniform_(self.input_projection.weight)
            if self.input_projection.bias is not None:
                nn.init.zeros_(self.input_projection.bias)
            
            if self.debug_mode:
                print(f"✅ 投影层已重建: {input_dim} -> {self._hidden_dim}")
        
        # 确保投影层存在且维度正确
        self._ensure_input_projection(input_dim, raw_data.device)
        
        # 输入投影
        x = self.input_projection(raw_data)  # [B, n, hidden_dim]
        
        # 为forward模式创建虚拟标签
        dummy_labels = torch.full((B, n), self.unknown_label_id, device=raw_data.device, dtype=torch.long)
        label_emb = self.label_embedding(dummy_labels)  # [B, n, hidden_dim]
        
        # 结合特征和标签
        x = self._combine_features_and_labels(x, label_emb)  # [B, n, actual_transformer_dim]
        
        # 位置编码
        x = self.pos_encoding(x)
        
        # Transformer层
        for layer in self.transformer_layers:
            x = layer(x)
        
        # 最终标准化
        x = self.final_norm(x)  # [B, n, actual_transformer_dim]
        
        if return_features:
            logits = self.classification_head(x)  # [B, n, n_categories]
            features = self.feature_head(x)       # [B, n, pe_dim]
            return logits, features
        else:
            # 兼容模式：返回原格式
            features = self.feature_head(x)
            
            lap_output_dim = self.model_dim + n + self.pe_dim
            Z_lap_out = torch.zeros(B, n, lap_output_dim, device=raw_data.device)
            
            copy_dim = min(input_dim, lap_output_dim, 32)
            if copy_dim > 0:
                Z_lap_out[:, :, :copy_dim] = raw_data[:, :, :copy_dim]
            
            if self.model_dim + n <= lap_output_dim:
                Z_lap_out[:, :, self.model_dim:self.model_dim + n] = torch.eye(n, device=raw_data.device).unsqueeze(0).expand(B, -1, -1)
            
            pe_output_dim = 2 * n + self.pe_dim
            Z_pe_out = torch.zeros(B, n, pe_output_dim, device=raw_data.device)
            Z_pe_out[:, :, -self.pe_dim:] = features
            
            return Z_lap_out, Z_pe_out
    
    def _icl_train_step(self, pe_features, labels, labeled_indices, context_indices, query_indices, **kwargs):
        """内部ICL训练步骤"""
        return self.train_step(
            raw_data=pe_features,
            labels=labels,
            labeled_indices=labeled_indices,
            context_indices=context_indices,
            query_indices=query_indices,
            **kwargs
        )
    
    def train_step(self,
                   raw_data=None,
                   pe_features=None,
                   labels=None,
                   labeled_indices=None,
                   context_indices=None,
                   query_indices=None,
                   real_lap=None,
                   real_adj=None,
                   real_ev=None,
                   test_mode=0,
                   return_detailed=False):
        """
        🎯 性能优化的训练步骤
        """
        
        if self.debug_mode:
            print(f"\n{'='*80}")
            print(f"🎯 性能优化训练: Context数据分析")
            print(f"{'='*80}")
        
        if raw_data is None:
            raw_data = pe_features
        if raw_data is None:
            raise ValueError("Either raw_data or pe_features must be provided")
        
        B, n_samples, input_dim = raw_data.shape
        device = raw_data.device
        
        # 创建context-query序列
        sequences, context_masks, label_sequences, actual_context_sizes, actual_query_sizes, icl_attention_mask = \
            self._create_context_query_sequence(raw_data, labels, labeled_indices, context_indices, query_indices)
        
        # 添加context指示符
        context_indicators = context_masks.long()
        context_indicator_emb = self.context_indicator(context_indicators)
        sequences = sequences + context_indicator_emb
        
        # 通过Transformer处理序列（使用attention mask）
        for layer_idx, layer in enumerate(self.transformer_layers):
            batch_outputs = []
            for b in range(B):
                seq_len = actual_context_sizes[b] + actual_query_sizes[b]
                if seq_len == 0:
                    batch_outputs.append(sequences[b:b+1])
                    continue
                
                batch_seq = sequences[b:b+1, :seq_len, :]
                batch_mask = icl_attention_mask[b, :seq_len, :seq_len]
                
                float_mask = torch.zeros_like(batch_mask, dtype=torch.float)
                float_mask.masked_fill_(~batch_mask, float('-inf'))
                
                batch_output = layer(batch_seq, mask=float_mask)
                
                if batch_output.size(1) < sequences.size(1):
                    pad_size = sequences.size(1) - batch_output.size(1)
                    batch_output = torch.cat([
                        batch_output,
                        torch.zeros(1, pad_size, self.actual_transformer_dim, device=device)
                    ], dim=1)
                
                batch_outputs.append(batch_output)
            
            sequences = torch.cat(batch_outputs, dim=0)
        
        sequences = self.final_norm(sequences)
        
        # 计算分类logits
        logits = self.classification_head(sequences)
        
        # 损失计算
        lap_loss = torch.tensor(0.0, device=device)
        pe_loss = torch.tensor(0.0, device=device)
        
        if self.icl_weight <= 0:
            icl_query_loss = torch.tensor(0.0, device=device)
            icl_query_acc = torch.tensor(0.0, device=device)
            total_loss = lap_loss + pe_loss
            if return_detailed:
                return total_loss, lap_loss, pe_loss, icl_query_loss, icl_query_acc, {
                    'context_sizes': actual_context_sizes,
                    'query_sizes': actual_query_sizes,
                    'feature_combination': self.feature_combination
                }
            return total_loss, lap_loss, pe_loss, icl_query_loss, icl_query_acc
        
        # 计算query样本的损失和准确率
        icl_losses = []
        icl_accs = []
        
        if self.debug_mode:
            print(f"\n🎯 性能分析: Query预测")
        
        for batch_idx in range(B):
            context_size = actual_context_sizes[batch_idx]
            query_size = actual_query_sizes[batch_idx]
            
            if query_size == 0:
                continue
            
            query_start = context_size
            query_end = context_size + query_size
            
            query_logits = logits[batch_idx, query_start:query_end]
            query_labels = label_sequences[batch_idx, query_start:query_end].long()
            
            if len(query_logits) > 0:
                if self.label_smoothing > 0:
                    query_loss = F.cross_entropy(
                        query_logits, query_labels, 
                        reduction='mean', label_smoothing=self.label_smoothing
                    )
                else:
                    query_loss = F.cross_entropy(query_logits, query_labels, reduction='mean')
                
                icl_losses.append(query_loss)
                
                with torch.no_grad():
                    query_pred = torch.argmax(query_logits, dim=-1)
                    query_acc = (query_pred == query_labels).float().mean()
                    icl_accs.append(query_acc)
                    
                    if self.debug_mode and batch_idx < 2:
                        # 计算预测置信度
                        probs = torch.softmax(query_logits, dim=-1)
                        max_probs = torch.max(probs, dim=-1)[0]
                        avg_confidence = max_probs.mean().item()
                        
                        print(f"   Batch {batch_idx} (Context={context_size}):")
                        print(f"     Query损失: {query_loss.item():.4f}")
                        print(f"     Query准确率: {query_acc.item():.4f}")
                        print(f"     平均置信度: {avg_confidence:.4f}")
                        print(f"     预测分布: {probs.mean(dim=0).tolist()}")
        
        # 聚合损失和准确率
        if icl_losses:
            icl_query_loss = torch.stack(icl_losses).mean()
            icl_query_acc = torch.stack(icl_accs).mean()
        else:
            icl_query_loss = torch.tensor(0.0, device=device)
            icl_query_acc = torch.tensor(0.0, device=device)
        
        total_loss = (self.lap_weight * lap_loss + 
                     self.pe_weight * pe_loss + 
                     self.icl_weight * icl_query_loss)
        
        if self.debug_mode:
            print(f"\n🎯 性能总结:")
            print(f"   平均Context大小: {np.mean(actual_context_sizes):.1f}")
            print(f"   ICL Query损失: {icl_query_loss.item():.6f}")
            print(f"   ICL Query准确率: {icl_query_acc.item():.6f}")
            print(f"   有效batch数: {len(icl_losses)}/{B}")
            
            # 🎯 关键：分析Context大小对性能的影响
            if len(icl_accs) > 1:
                context_acc_pairs = [(actual_context_sizes[i], icl_accs[i].item()) for i in range(len(icl_accs))]
                context_acc_pairs.sort(key=lambda x: x[0])  # 按context大小排序
                print(f"   Context-准确率关系: {context_acc_pairs}")
        
        if return_detailed:
            return total_loss, lap_loss, pe_loss, icl_query_loss, icl_query_acc, {
                'context_sizes': actual_context_sizes,
                'query_sizes': actual_query_sizes,
                'sequences': sequences,
                'logits': logits,
                'context_masks': context_masks,
                'icl_attention_mask': icl_attention_mask,
                'feature_combination': self.feature_combination,
                'performance_info': {
                    'valid_batches': len(icl_losses),
                    'total_batches': B,
                    'icl_losses': [loss.item() for loss in icl_losses],
                    'icl_accs': [acc.item() for acc in icl_accs],
                    'context_sizes': actual_context_sizes,
                    'avg_context_size': np.mean(actual_context_sizes) if actual_context_sizes else 0
                }
            }
        
        return total_loss, lap_loss, icl_query_loss, icl_query_acc, icl_query_acc
    
    def test_step(self, *args, **kwargs):
        """测试步骤，复用train_step"""
        return self.train_step(*args, **kwargs)
    
    def evaluate_unlabeled(self, raw_data, labels, labeled_indices, context_indices, unlabeled_indices):
        """评估未标记样本的准确率（性能优化版）"""
        with torch.no_grad():
            B, n_samples, input_dim = raw_data.shape
            device = raw_data.device
            
            if self.debug_mode:
                print(f"\n🎯 性能评估: 未标记样本")
            
            self._ensure_input_projection(input_dim, device)
            
            all_accs = []
            context_size_acc_pairs = []
            
            for batch_idx in range(B):
                labeled_idx = labeled_indices[batch_idx]
                context_idx = context_indices[batch_idx]
                unlabeled_idx = unlabeled_indices[batch_idx]
                
                # 过滤有效索引
                valid_context_mask = context_idx < len(labeled_idx)
                valid_context_idx = context_idx[valid_context_mask]
                
                if len(valid_context_idx) == 0 or len(unlabeled_idx) == 0:
                    continue
                
                context_size = len(valid_context_idx)
                
                # 获取context样本
                context_sample_idx = labeled_idx[valid_context_idx]
                context_features = self.input_projection(raw_data[batch_idx, context_sample_idx].unsqueeze(0))
                context_labels = labels[batch_idx, context_sample_idx]
                
                # 添加位置编码和标签信息
                context_features = self.pos_encoding(context_features)
                context_label_emb = self.label_embedding(context_labels.long()).unsqueeze(0)
                context_enhanced = self._combine_features_and_labels(context_features, context_label_emb)
                
                # 处理未标记样本
                unlabeled_features = self.input_projection(raw_data[batch_idx, unlabeled_idx].unsqueeze(0))
                unlabeled_features = self.pos_encoding(unlabeled_features)
                
                # 使用未知标签
                unlabeled_unknown_labels = torch.full((len(unlabeled_idx),), self.unknown_label_id,
                                                    device=device, dtype=torch.long).unsqueeze(0)
                unlabeled_label_emb = self.label_embedding(unlabeled_unknown_labels)
                unlabeled_enhanced = self._combine_features_and_labels(unlabeled_features, unlabeled_label_emb)
                
                # 拼接序列
                full_sequence = torch.cat([context_enhanced, unlabeled_enhanced], dim=1)
                
                # 添加context指示符
                context_indicators = torch.cat([
                    torch.ones(context_size, device=device),
                    torch.zeros(len(unlabeled_idx), device=device)
                ]).long().unsqueeze(0)
                
                context_indicator_emb = self.context_indicator(context_indicators)
                full_sequence = full_sequence + context_indicator_emb
                
                # 创建正确的attention mask
                query_size = len(unlabeled_idx)
                seq_len = context_size + query_size
                
                attention_mask = torch.zeros(seq_len, seq_len, dtype=torch.bool, device=device)
                
                # Context可以attend到所有位置
                attention_mask[:context_size, :seq_len] = True
                
                # Query只能attend到context + 自己
                for q_idx in range(query_size):
                    q_pos = context_size + q_idx
                    attention_mask[q_pos, :context_size] = True
                    attention_mask[q_pos, q_pos] = True
                
                # 转换mask格式
                float_mask = torch.zeros_like(attention_mask, dtype=torch.float)
                float_mask.masked_fill_(~attention_mask, float('-inf'))
                
                # 通过Transformer
                for layer in self.transformer_layers:
                    full_sequence = layer(full_sequence, mask=float_mask)
                
                full_sequence = self.final_norm(full_sequence)
                
                # 获取未标记样本的预测
                unlabeled_logits = self.classification_head(full_sequence[:, context_size:, :])
                unlabeled_pred = torch.argmax(unlabeled_logits.squeeze(0), dim=-1)
                
                # 计算准确率
                unlabeled_true = labels[batch_idx, unlabeled_idx]
                acc = (unlabeled_pred == unlabeled_true).float().mean()
                all_accs.append(acc.item())
                context_size_acc_pairs.append((context_size, acc.item()))
                
                if self.debug_mode and batch_idx < 3:
                    print(f"   Batch {batch_idx}: Context={context_size}, 准确率={acc.item():.4f}")
            
            avg_acc = np.mean(all_accs) if all_accs else 0.0
            
            if self.debug_mode:
                print(f"   平均准确率: {avg_acc:.6f}")
                # 分析Context大小对准确率的影响
                if context_size_acc_pairs:
                    context_size_acc_pairs.sort(key=lambda x: x[0])
                    print(f"   Context-准确率关系: {context_size_acc_pairs[:5]}...")
            
            return avg_acc
    
    def save_model(self, path_prefix):
        """保存模型"""
        model_state_path = f"{path_prefix}_small_transformer.pth"
        config_path = f"{path_prefix}_config.pth"
        full_path = f"{path_prefix}_full.pth"
        
        torch.save(self.state_dict(), model_state_path)
        
        config = {
            'n_samples': self.n_samples,
            'raw_dim': self.raw_dim,
            'pe_dim': self.pe_dim,
            'n_categories': self.n_categories,
            'hidden_dim': self.hidden_dim,
            'n_layers': self.n_layers,
            'lap_weight': self.lap_weight,
            'pe_weight': self.pe_weight,
            'icl_weight': self.icl_weight,
            'max_context_size': self.max_context_size,
            'use_learned_pe': self.use_learned_pe,
            'temperature': self.temperature,
            'use_contrastive_loss': self.use_contrastive_loss,
            'contrastive_weight': self.contrastive_weight,
            'label_smoothing': self.label_smoothing,
            'debug_mode': self.debug_mode,
            'feature_combination': self.feature_combination
        }
        torch.save(config, config_path)
        torch.save(config, full_path)
        
        if self.debug_mode:
            print(f"🎯 性能优化模型已保存到 {path_prefix}")
        return True
    
    def load_model(self, path_prefix, map_location=None):
        """加载模型"""
        if map_location is None:
            map_location = self.device
        
        model_state_path = f"{path_prefix}_small_transformer.pth"
        
        try:
            if os.path.exists(model_state_path):
                state_dict = torch.load(model_state_path, map_location=map_location)
                self.load_state_dict(state_dict, strict=False)
                if self.debug_mode:
                    print(f"🎯 性能优化模型已从 {model_state_path} 加载")
                return True
            else:
                if self.debug_mode:
                    print(f"❌ 模型文件未找到: {model_state_path}")
                return False
        except Exception as e:
            if self.debug_mode:
                print(f"❌ 加载模型失败: {e}")
            return False
    
    def count_parameters(self):
        """统计参数数量"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        print(f"🎯 性能优化版SmallScaleTransformer参数统计:")
        print(f"   总参数:     {total_params:,}")
        print(f"   可训练:     {trainable_params:,}")
        print(f"   内存估算:   {total_params * 4 / (1024**2):.2f} MB")
        print(f"   特征结合:   {self.feature_combination.upper()}")
        print(f"   Transformer维度: {self.actual_transformer_dim}")
        
        if self.debug_mode:
            print(f"\n📊 组件参数分布:")
            if self.input_projection is not None:
                input_params = sum(p.numel() for p in self.input_projection.parameters())
                print(f"   输入投影:     {input_params:,}")
            
            pos_params = sum(p.numel() for p in self.pos_encoding.parameters())
            label_params = self.label_embedding.num_embeddings * self.label_embedding.embedding_dim
            context_params = self.context_indicator.num_embeddings * self.context_indicator.embedding_dim
            transformer_params = sum(p.numel() for p in self.transformer_layers.parameters())
            cls_params = sum(p.numel() for p in self.classification_head.parameters())
            feature_params = sum(p.numel() for p in self.feature_head.parameters())
            proj_params = sum(p.numel() for p in self.feature_projection.parameters())
            
            print(f"   位置编码:     {pos_params:,}")
            print(f"   标签编码:     {label_params:,}")
            print(f"   上下文指示:   {context_params:,}")
            print(f"   特征投影:     {proj_params:,}")
            print(f"   Transformer:  {transformer_params:,}")
            print(f"   分类头:       {cls_params:,}")
            print(f"   特征头:       {feature_params:,}")
        
        return total_params

# =================== 创建函数 ===================

def create_small_transformer(n_samples=100, pe_dim=4, n_categories=2, raw_dim=None, 
                            debug_mode=True, **kwargs):
    """
    创建性能优化的CONCAT版SmallScaleTransformer
    
    🎯 目标：让不同context size的性能差异最大化
    🔧 修复：自动处理维度不匹配问题
    
    Args:
        n_samples: 样本数量
        pe_dim: 位置编码维度  
        n_categories: 类别数量
        raw_dim: 输入特征维度（如果不确定，设为None让模型自动推断）
        debug_mode: 是否开启调试模式
        **kwargs: 其他参数
    
    Returns:
        SmallScaleTransformer: 性能优化的模型
    """
    
    # 🎯 性能优化的默认配置
    default_config = {
        'hidden_dim': 512,          # 增大隐藏维度以提升容量
        'n_layers': 8,              # 增加层数以提升表达能力
        'n_heads': 16,              # 增加注意力头数
        'dropout': 0.05,            # 降低dropout以避免信息丢失
        'icl_weight': 1.0,          # 专注ICL任务
        'lap_weight': 0.0,          # 关闭无关损失
        'pe_weight': 0.0,           # 关闭无关损失
        'max_context_size': 50,
        'use_learned_pe': True,     # 使用学习的位置编码
        'temperature': 1.0,
        'auto_init_projection': False,  # 🔧 关键修复：禁用自动初始化，避免维度冲突
        'use_contrastive_loss': False,
        'contrastive_weight': 0.1,
        'label_smoothing': 0.05,    # 轻微标签平滑
        'layer_scale_init': 1e-6,   # 更小的layer scale以稳定训练
        'debug_mode': debug_mode
    }
    
    default_config.update(kwargs)
    
    # 🔧 修复：如果raw_dim未指定或可能不准确，设为None让模型自动处理
    if raw_dim is not None:
        model_raw_dim = raw_dim
    else:
        model_raw_dim = None  # 让模型在首次使用时自动推断
        if debug_mode:
            print(f"🔧 raw_dim未指定，将根据实际输入自动推断维度")
    
    if debug_mode:
        print(f"🎯 创建性能优化版SmallScaleTransformer")
        print(f"   目标: 最大化不同context size的性能差异")
        print(f"   配置: CONCAT模式, 大容量, 深层网络")
        print(f"   维度处理: 自动适配输入维度，避免冲突")
    
    model = SmallScaleTransformer(
        n_samples=n_samples,
        pe_dim=pe_dim,
        n_categories=n_categories,
        raw_dim=model_raw_dim,
        **default_config
    )
    
    return model

# =================== 性能测试函数 ===================

def test_context_performance_scaling():
    """测试不同Context大小的性能scaling"""
    print("🎯 测试Context大小对性能的影响")
    print("==============================")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建性能优化模型
    model = create_small_transformer(
        n_samples=100, n_categories=2, raw_dim=512,
        debug_mode=True
    )
    model = model.to(device)
    
    # 测试不同的context大小
    context_sizes_to_test = [3, 10, 20, 39]
    results = {}
    
    for context_size in context_sizes_to_test:
        print(f"\n🔬 测试Context大小: {context_size}")
        print("-" * 40)
        
        # 准备数据
        batch_size = 4
        n_samples = 100
        n_labeled = 40
        query_size = n_labeled - context_size
        input_dim = 512
        
        raw_data = torch.randn(batch_size, n_samples, input_dim, device=device)
        labels = torch.randint(0, 2, (batch_size, n_samples), device=device)
        
        labeled_indices = torch.stack([
            torch.randperm(n_samples)[:n_labeled] for _ in range(batch_size)
        ]).to(device)
        
        context_indices = torch.stack([
            torch.randperm(n_labeled)[:context_size] for _ in range(batch_size)
        ]).to(device)
        
        all_labeled_indices = torch.arange(n_labeled).expand(batch_size, n_labeled).to(device)
        context_mask = torch.zeros(batch_size, n_labeled, dtype=torch.bool, device=device)
        for i in range(batch_size):
            context_mask[i].scatter_(0, context_indices[i], True)
        query_indices = all_labeled_indices[~context_mask].view(batch_size, query_size).to(device)
        
        # 运行训练步骤
        model.train()
        total_loss, lap_loss, pe_loss, icl_loss, icl_acc, details = model.train_step(
            raw_data=raw_data,
            labels=labels,
            labeled_indices=labeled_indices,
            context_indices=context_indices,
            query_indices=query_indices,
            return_detailed=True
        )
        
        results[context_size] = {
            'loss': icl_loss.item(),
            'accuracy': icl_acc.item(),
            'context_size': context_size,
            'query_size': query_size
        }
        
        print(f"结果: 损失={icl_loss.item():.4f}, 准确率={icl_acc.item():.4f}")
    
    print(f"\n🎯 性能scaling总结:")
    print("Context | Query | 损失   | 准确率 | 提升")
    print("-" * 45)
    baseline_acc = None
    for context_size, result in results.items():
        acc = result['accuracy']
        if baseline_acc is None:
            baseline_acc = acc
            improvement = "基线"
        else:
            improvement = f"+{(acc - baseline_acc):.3f}"
        
        print(f"{context_size:7d} | {result['query_size']:5d} | {result['loss']:6.4f} | {acc:6.4f} | {improvement}")
    
    # 检查是否有明显的性能提升
    acc_values = [r['accuracy'] for r in results.values()]
    min_acc = min(acc_values)
    max_acc = max(acc_values)
    improvement_range = max_acc - min_acc
    
    print(f"\n🎯 分析:")
    print(f"   最低准确率: {min_acc:.4f}")
    print(f"   最高准确率: {max_acc:.4f}")
    print(f"   提升范围:   {improvement_range:.4f}")
    
    if improvement_range > 0.1:
        print(f"   ✅ 性能scaling良好! Context大小有明显影响")
    elif improvement_range > 0.05:
        print(f"   ⚠️ 性能scaling中等，还有提升空间")
    else:
        print(f"   ❌ 性能scaling不足，需要调试!")
    
    return model, results

def debug_performance_issues():
    """专门诊断性能问题的函数"""
    print("🚨 ICL性能问题诊断器")
    print("====================")
    print("如果你的结果是:")
    print("Context 3:  ICL: 0.683±0.000")
    print("Context 20: ICL: 0.688±0.000") 
    print("Context 39: ICL: 0.685±0.000")
    print()
    print("🔍 可能的问题:")
    print("1. 🚨 Attention Mask失效 - Query仍能看到其他query")
    print("2. 🚨 标签泄露 - Query能看到真实标签信息")
    print("3. 🚨 索引错误 - Context/Query索引计算有bug")
    print("4. 🚨 特征混合不当 - ADD模式信息丢失")
    print("5. 🚨 学习率问题 - 太大导致无法学习ICL模式")
    print()
    print("🎯 解决方案:")
    print("1. 使用这个性能优化版本（强制CONCAT模式）")
    print("2. 增大模型容量 (hidden_dim=512, n_layers=8)")
    print("3. 降低dropout (0.05) 以保留更多信息")
    print("4. 使用详细调试信息验证每个组件")
    print()
    print("🔧 用法:")
    print("model = create_small_transformer(debug_mode=True)")
    print("# 观察调试输出，确认:")
    print("# - Context大小是否正确")
    print("# - Query是否使用unknown标签")
    print("# - Attention mask是否阻止query间交互")
    print("# - 不同context大小是否有性能差异")

if __name__ == "__main__":
    # 运行性能诊断
    debug_performance_issues()
    
    print("\n" + "="*60)
    # 测试Context性能scaling
    model, results = test_context_performance_scaling()
    
    print(f"\n📋 如果性能scaling仍然不足，请检查:")
    print(f"   1. 训练数据质量 - 标签是否正确")
    print(f"   2. 学习率设置 - 可能需要更小的学习率")
    print(f"   3. 训练步数 - 可能需要更多epoch")
    print(f"   4. 特征质量 - VGG特征是否有区分度")
    print(f"   5. 调试输出 - 查看详细的中间结果")