import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import numpy as np
try:
    from .transformer_e import Transformer_E
    from .transformer_rbf_modified import Transformer_RBF
    from .icl import InContextClassifier,InContextClassifier_Ori,InContextClassifier_Ori_Reset_Layers
except:
    from transformer_e import Transformer_E
    from transformer_rbf_modified import Transformer_RBF
    from icl import InContextClassifier,InContextClassifier_Ori,InContextClassifier_Ori_Reset_Layers
# from .training import TrainingLogger, train_logistic_regression, train_rkhs_classifier

# torch.serialization.add_safe_globals([Transformer_RBF])
# torch.serialization.add_safe_globals([InContextClassifier])
# torch.serialization.add_safe_globals([Transformer_E])

import os
import torch

# Save the original torch.load function
_original_torch_load = torch.load

# Define a new function that forces weights_only=False
def custom_torch_load(*args, **kwargs):
    if "weights_only" not in kwargs:
        kwargs["weights_only"] =False
    return _original_torch_load(*args, **kwargs)

# Override torch.load globally
torch.load = custom_torch_load

def save_or_load_variables(real_ev_norm, labels, labeled_indices, context_indices, query_indices, 
                           save_path="/work/jf381/code/code/ICL_Jay/cache/saved_variables"):
    """
    检查变量是否已保存到本地，如果没有则保存，如果有则加载。
    
    参数:
        real_ev_norm: 归一化的真实特征向量
        labels: 标签
        labeled_indices: 有标签的索引
        context_indices: 上下文索引
        query_indices: 查询索引
        save_path: 保存路径，默认为'./saved_variables'
    
    返回:
        加载或原始的变量元组
    """
    # 创建保存目录（如果不存在）
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    # 定义各个变量的文件路径
    real_ev_path = os.path.join(save_path, "real_ev_norm.pt")
    labels_path = os.path.join(save_path, "labels.pt")
    labeled_indices_path = os.path.join(save_path, "labeled_indices.pt")
    context_indices_path = os.path.join(save_path, "context_indices.pt")
    query_indices_path = os.path.join(save_path, "query_indices.pt")
    
    # 如果文件已存在，加载变量
    if os.path.exists(real_ev_path) and os.path.exists(labels_path) and \
       os.path.exists(labeled_indices_path) and os.path.exists(context_indices_path) and \
       os.path.exists(query_indices_path):
        print("加载已保存的变量...")
        real_ev_norm = torch.load(real_ev_path)
        labels = torch.load(labels_path)
        labeled_indices = torch.load(labeled_indices_path)
        context_indices = torch.load(context_indices_path)
        query_indices = torch.load(query_indices_path)
    else:
        # 否则，保存变量
        print("保存变量到本地...")
        torch.save(real_ev_norm, real_ev_path)
        torch.save(labels, labels_path)
        torch.save(labeled_indices, labeled_indices_path)
        torch.save(context_indices, context_indices_path)
        torch.save(query_indices, query_indices_path)
    
    return real_ev_norm, labels, labeled_indices, context_indices, query_indices



import torch
import torch.nn as nn
import torch.nn.functional as F


class LogisticRegressionClassifier(nn.Module):
    """
    Logistic regression classifier with the same interface as other classifiers
    """
    def __init__(self, n_categories=2, pe_dim=4, device=None):
        super().__init__()
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        self.n_categories = n_categories
        self.pe_dim = pe_dim
        
        # Create a logistic regression model based on classification type



    def train_step(self, pe_features, labels, labeled_indices, context_indices, query_indices,epochs=1000,lr=0.1):
        """
        Training step for logistic regression classifier.
        
        Args:
            pe_features: Features [batch_size, n_samples, pe_dim]
            labels: Labels [batch_size, n_samples]
            labeled_indices: Indices of labeled samples [batch_size, n_labeled]
            context_indices: Indices of context samples [batch_size, context_size]
            query_indices: Indices of query samples [batch_size, query_size]
            
        Returns:
            total_loss: Total loss
            context_loss: Context loss
            query_loss: Query loss
            query_accuracy: Query accuracy
            query_pred_labels: Predicted query labels
        """
        batch_size = pe_features.size(0)
        context_size = context_indices.size(1)
        query_size = query_indices.size(1)
        
        labeled_pe_features = pe_features[torch.arange(batch_size).unsqueeze(-1), labeled_indices]
        # labeled_pe_features = pe_features
        context_features = labeled_pe_features[torch.arange(batch_size).unsqueeze(-1), context_indices]
        query_features = labeled_pe_features[torch.arange(batch_size).unsqueeze(-1), query_indices]
        # Get corresponding labels
        context_labels = labels.gather(-1, context_indices)
        query_labels = labels.gather(-1, query_indices)
        # import pdb
        # pdb.set_trace()
        # Reshape for batch processing
        context_features_flat = context_features.reshape(-1, self.pe_dim).detach()
        context_labels_flat = context_labels.reshape(-1).detach()
        query_features_flat = query_features.reshape(-1, self.pe_dim).detach()
        query_labels_flat = query_labels.reshape(-1).detach()

        # Forward pass
        if self.n_categories == 2:
            # Binary classification
            model = nn.Linear(self.pe_dim, 1).to(self.device)
            optimizer = torch.optim.SGD(model.parameters(), lr=lr)
            for _ in range(epochs):
                optimizer.zero_grad()
                context_logits = model(context_features_flat).squeeze()
                context_labels_float = context_labels_flat.float()
                context_loss = F.binary_cross_entropy_with_logits(context_logits, context_labels_float)
                context_loss.backward()
                optimizer.step()
                print(context_loss)

            with torch.no_grad():
                query_logits = model(query_features_flat).squeeze()
                query_probs = torch.sigmoid(query_logits)
                query_labels_float = query_labels_flat.float()
                query_loss = F.binary_cross_entropy_with_logits(query_logits, query_labels_float)
                query_pred_labels = (query_probs > 0.5).long()
        else:
            model = nn.Linear(self.pe_dim, n_categories).to(self.device)
            optimizer = torch.optim.SGD(model.parameters(), lr=lr)
            for _ in range(epochs):
                optimizer.zero_grad()
                context_logits = model(context_features_flat).squeeze()
                context_labels_float = context_labels_flat.float()
                context_loss = F.cross_entropy(context_logits, context_labels_float)
                context_loss.backward()
                optimizer.step()

            with torch.no_grad():
                query_logits = model(query_features_flat).squeeze()
                query_labels_float = query_labels_flat.float()
                query_loss = F.binary_cross_entropy_with_logits(query_logits, query_labels_flat)
                query_pred_labels = torch.argmax(query_logits, dim=1)

        # Reshape predictions back to batch form
        query_pred_labels = query_pred_labels.reshape(batch_size, query_size)
        
        # Calculate accuracy
        query_accuracy = (query_pred_labels == query_labels).float().mean()
        total_loss = context_loss + query_loss
        return total_loss, context_loss, query_loss, query_accuracy, query_pred_labels

# 添加RKHS分类器类
class RKHSClassifier(nn.Module):
    """
    RKHS分类器，实现与InContextClassifier相似的接口但使用RKHS方法
    """
    def __init__(self, n_categories=2, kernel='rbf', pe_dim=4, n_outputs=None, use_ff=True, device=None):
        super().__init__()
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        self.n_categories = n_categories
        self.kernel_type = kernel
        self.pe_dim = pe_dim
        self.n_outputs = n_outputs if n_outputs is not None else n_categories
        self.use_ff = use_ff
        
        # 可能的内核参数
        self.sigma = nn.Parameter(torch.ones(1, device=self.device) * 0.1)
        
        # 如果使用前馈网络
        if self.use_ff:
            self.ff_layers = nn.Sequential(
                nn.Linear(pe_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, n_categories)
            ).to(self.device)
    
    def kernel(self, x, y=None):
        """
        计算核函数
        
        Args:
            x: 第一组特征 [batch_size, n1, pe_dim]
            y: 第二组特征 [batch_size, n2, pe_dim]，默认与x相同
            
        Returns:
            核函数值 [batch_size, n1, n2]
        """
        if y is None:
            y = x
            
        if self.kernel_type == 'linear':
            return torch.bmm(x, y.transpose(1, 2))
        elif self.kernel_type == 'rbf':
            # 计算RBF核函数: k(x,y) = exp(-||x-y||^2 / (2 * sigma^2))
            batch_size, n1, _ = x.shape
            _, n2, _ = y.shape
            
            # 计算 ||x-y||^2
            x_unsqueezed = x.unsqueeze(2)  # [batch_size, n1, 1, pe_dim]
            y_unsqueezed = y.unsqueeze(1)  # [batch_size, 1, n2, pe_dim]
            dist_squared = torch.sum((x_unsqueezed - y_unsqueezed) ** 2, dim=3)  # [batch_size, n1, n2]
            
            # 应用RBF公式
            return torch.exp(-0.5 * dist_squared / (self.sigma ** 2))
        else:
            raise ValueError(f"不支持的核函数类型: {self.kernel_type}")
    
    def train_step(self, pe_features, labels, labeled_indices, context_indices, query_indices):
        """
        训练步骤，接口与InContextClassifier兼容
        
        Args:
            pe_features: 位置编码特征 [batch_size, n_samples, pe_dim]
            labels: 标签 [batch_size, n_samples]
            labeled_indices: 有标签样本的索引 [batch_size, n_labeled]
            context_indices: 上下文样本的索引 [batch_size, context_size]
            query_indices: 查询样本的索引 [batch_size, query_size]
            
        Returns:
            total_loss: 总损失
            context_loss: 上下文损失
            query_loss: 查询损失
            query_accuracy: 查询准确率
            query_pred_labels: 预测的查询标签
        """
        batch_size = pe_features.size(0)
        n_labeled = labeled_indices.size(1)
        context_size = context_indices.size(1)
        query_size = query_indices.size(1)
        
        labeled_pe_features = pe_features[torch.arange(batch_size).unsqueeze(-1), labeled_indices]
        
        context_features = labeled_pe_features[torch.arange(batch_size).unsqueeze(-1), context_indices]
        query_features = labeled_pe_features[torch.arange(batch_size).unsqueeze(-1), query_indices]
        # Get corresponding labels
        context_labels = labels.gather(-1, context_indices)
        query_labels = labels.gather(-1, query_indices)

        # 使用RKHS方法预测
        if self.use_ff:
            # 使用前馈网络
            context_logits = self.ff_layers(context_features)
            query_logits = self.ff_layers(query_features)
        else:
            # 使用RKHS方法: 计算上下文和查询之间的核函数
            K_cc = self.kernel(context_features)  # [batch_size, context_size, context_size]
            K_qc = self.kernel(query_features, context_features)  # [batch_size, query_size, context_size]
            
            # 添加正则化项以确保稳定性
            reg = 1e-6 * torch.eye(K_cc.size(1), device=self.device).unsqueeze(0).expand_as(K_cc)
            K_cc_reg = K_cc + reg
            
            # 求解线性系统 alpha = K_cc^(-1) * y_c
            # 其中y_c是独热编码的标签
            y_c = F.one_hot(context_labels, self.n_categories).float()  # [batch_size, context_size, n_categories]
            
            # 为每个批次求解线性系统
            alpha = torch.zeros(batch_size, context_size, self.n_categories, device=self.device)
            for b in range(batch_size):
                for c in range(self.n_categories):
                    alpha[b, :, c] = torch.linalg.solve(K_cc_reg[b], y_c[b, :, c])
            
            # 计算查询预测
            query_logits = torch.bmm(K_qc, alpha)  # [batch_size, query_size, n_categories]
            context_logits = torch.bmm(K_cc, alpha)  # [batch_size, context_size, n_categories]
        
        # 计算损失
        context_loss = F.cross_entropy(context_logits.reshape(-1, self.n_categories), context_labels.reshape(-1))
        query_loss = F.cross_entropy(query_logits.reshape(-1, self.n_categories), query_labels.reshape(-1))
        total_loss = context_loss + query_loss
        


        query_loss = context_loss
        # 计算准确率
        query_pred_labels = torch.argmax(query_logits, dim=2)
        query_accuracy = (query_pred_labels == query_labels).float().mean()
        
        return total_loss, context_loss, query_loss, query_accuracy, query_pred_labels



###############################################################################
# End-to-End Lap+PE+ICL Transformer
###############################################################################
class EndToEndLapPEICLTransformer(nn.Module):
    def __init__(self,
                 n_samples=100,
                 raw_dim=3,  # expecting 3D input
                 # Lap model hyperparameters:
                 lap_n_layer=4, lap_n_head=2, lap_var=0.1,
                 # PE model hyperparameters:
                 pe_n_layer=6, pe_n_head=4, pe_var=0.1,
                 # ICL hyperparameters:
                 n_layer_icl=2, kernel='linear', n_categories=2, pe_dim=4,
                 # Loss weights:
                 lap_weight=1.0,
                 pe_weight=1.0,
                 icl_weight=1.0,
                 device=None,
                 use_ff=False,
                 icl_type=0,
                 use_cf=False
                 ):
        super().__init__()

        # import pdb
        # pdb.set_trace()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.n_samples = n_samples
        self.raw_dim = raw_dim  
        self.pe_dim = pe_dim
        self.n_categories = n_categories
        
        # 1) Laplacian predictor (RBF–activated transformer)
        self.lap_model = Transformer_RBF(
            n_layer=lap_n_layer,
            n_head=lap_n_head,
            d=n_samples,
            n=n_samples,  # d is set to n_samples as in its training
            k=pe_dim,     # extra feature dimension
            var=lap_var
        ).to(self.device)
        
        model_dim = self.model_dim = 1024
        # self.model_dim = 0
        # 2) PE predictor (Transformer_E)
        self.pe_model = Transformer_E(
            n_layer=pe_n_layer,
            n_head=pe_n_head,
            n=n_samples,
            d=n_samples,
            k=pe_dim,
            var=pe_var
        ).to(self.device)
        # import pdb
        # pdb.set_trace()
        # 3) In-Context Classifier
        # 3) 选择ICL模型或RKHS分类器
        self.classifier_type = 'both'
        use_ff = use_ff

        # if self.classifier_type == 'rkhs':
        #     # from .utils import RKHSClassifier
        self.rkhs = RKHSClassifier(
            n_categories=n_categories,
            kernel=kernel,
            pe_dim=pe_dim,
            n_outputs=n_categories,
            use_ff=use_ff,
            device=self.device
        )
        # from .utils import LogisticRegressionClassifier
        self.lr = LogisticRegressionClassifier(
            n_categories=n_categories,
            pe_dim=pe_dim,
            device=self.device)
        # else:  # Default to ICL
        if(icl_type==0):
            self.icl_tf = InContextClassifier(
                n_layers=n_layer_icl,
                n_categories=n_categories,
                kernel=kernel,
                pe_dim=pe_dim,
                use_ff=use_ff,
            ).to(self.device)
        elif(icl_type==1):
            self.icl_tf = InContextClassifier_Ori(
                n_layers=n_layer_icl,
                n_categories=n_categories,
                kernel=kernel,
                pe_dim=pe_dim,
                use_ff=use_ff,
                use_ct=use_cf,
            ).to(self.device)
        elif(icl_type==2):
            self.icl_tf = InContextClassifier_Ori_Reset_Layers(
                n_layers=n_layer_icl,
                n_categories=n_categories,
                kernel=kernel,
                pe_dim=pe_dim,
                use_ff=use_ff,
                use_ct=use_cf,
            ).to(self.device)
        self.lap_weight = lap_weight
        self.pe_weight = pe_weight
        self.icl_weight = icl_weight

    def forward(self, raw_data, real_lap=None, real_adj=None, real_ev=None):
        """
        Expects raw_data of shape [B, n_samples, raw_dim] (with raw_dim=3).
        Returns (Z_lap_out, Z_pe_out):
          - Z_lap_out: output of the Laplacian predictor.
            (Its columns [n : 2*n] hold the predicted Laplacian.)
          - Z_pe_out: output of the PE predictor.
        """

        
        B = raw_data.size(0)
        n = self.n_samples
        d_model = self.model_dim +  n + self.pe_dim  # total input dim expected by lap_model and pe_model
        
        # Build the input for the Laplacian predictor.
        # (We fill the first 'raw_dim' columns with the raw (x,y,z) coords.)
        Z_lap_in = torch.zeros(B, n, d_model, device=self.device)

        # 1 raw * 100 
        # import pdb
        # pdb.set_trace()
        raw_dim = raw_data.shape[-1]
        # raw_data = raw_data * 0
        # import pdb
        # pdb.set_trace()
        # noise_level = 0
        Z_lap_in[:, :, :raw_dim] = raw_data
        # print(noise_level)
        # Z_lap_in[:, :, :raw_dim] = torch.rand_like(raw_data) * 1
        Z_lap_in = Z_lap_in * 1
        # print('123')
        # print(raw_data)
        # Z_lap_in = Z_lap_in * 1000
        # Z_lap_in =torch.rand_like(Z_lap_in)
        # Get the output from the laplacian predictor.
        Z_lap_out = self.lap_model(Z_lap_in)
        # Z_lap_out[:,:, self.model_dim:self.model_dim +  n] = Z_lap_out[:,:, 0:0 +  n]+Z_lap_out[:,:, self.model_dim:self.model_dim +  n]
        
        # Z_lap_out[:,:, self.model_dim:self.model_dim +  n] = Z_lap_out[:,:, self.model_dim:self.model_dim +  n] * 10
        # Z_lap_out[:,:, self.model_dim:self.model_dim +  n] = torch.rand_like(Z_lap_out[:,:, self.model_dim:self.model_dim +  n])* 100
        # print(Z_lap_out[0][0][0:1024])
        # print(Z_lap_out[0][0][1024:])
        # Z_lap_out = Z_lap_out * 0
        # Optionally replace predicted values with ground truth
        # if real_lap is not None:
            # Z_lap_out[:, :, self.model_dim:self.model_dim +  n] = torch.rand_like(real_lap) * 100  # shape [B, n, n]
            # Z_lap_out[:, :, self.model_dim:self.model_dim +  n] = real_lap * 100  # shape [B, n, n]
        # print(real_lap)
        # real_lap[]
        if real_adj is not None:
            Z_lap_out[:, :, 0*n:1*n] = real_adj
        import pdb
        # pdb.set_trace()
        # 创建PE模型的输入tensor

        d_model =  2 * n + self.pe_dim  # total input dim expected by lap_model and pe_model

        Z_pe_in = torch.zeros(B, n, d_model, device=self.device)
        
        # 复制拉普拉斯矩阵部分到PE模型输入的前n列
        # 假设我们要将拉普拉斯矩阵放在PE输入的前n列
        Z_pe_in[:, :, :n] = Z_lap_out[:, :, self.model_dim:self.model_dim +  n]
        # Z_pe_in[:, :, :n] = 1
        # Z_lap_out = Z_lap_out
        # Z_pe_in[:, :, 0:n] =  torch.rand_like(Z_pe_in[:, :, 0:n]) * 10
        # Z_pe_in =torch.rand_like(Z_pe_in)
        # Z_pe_in[:, :, 0:n] = torch.rand_like(Z_pe_in[:, :, 0:n])
        # Z_pe_in[:, :, n:n*2] = Z_lap_out[:, :, n:2*n]
        # Z_pe_in =  
        # print(Z_pe_in[0][0])
        # Z_pe_in[:, :, n:] = 0

        # Z_pe_in[:, :, :self.raw_dim] = raw_data
        import pdb
        # pdb.set_trace()
        # Z_pe_in[:, :, 2 * n:] = 0

        # Z_pe_in[:, :, n:] = 0
        # Z_lap_out
        # Z_pe_in = torch.zeros(B, n, d_model, device=self.device)
        # Z_pe_in[0:n] = Z_lap_out[-(n+self.pe_dim):-self.pe_dim]
        # Z_pe_in = Z_lap_out
        # Z_lap_out[-n+d:-d] = 
        # Z_pe_out = Z_lap_out = Z_pe_in
        # Z_pe_in = Z_lap_in
        # Z_pe_in[:, :, :n] = real_lap
        # real_lap = torch.rand_like(real_lap) * 1
        # Z_pe_in[:, :, :n] = real_lap
        # Z_pe_in[:, :, n:2*n] = real_lap
        # Feed the entire output of the laplacian predictor to the PE model.
        # Z_pe_in = Z_lap_in
        # Z_pe_in[:, :, self.model_dim:self.model_dim +  n]  = self.pe_model(Z_pe_in)
        Z_pe_out = self.pe_model(Z_pe_in)
        if real_ev is not None:
            Z_pe_out[:, :, n +  n:] = real_ev + torch.rand_like(real_ev) * 1

        # Z_pe_out =torch.rand_like(Z_pe_out)
        return Z_lap_out, Z_pe_out

    def train_step(self,
                   raw_data,
                   labels,
                   labeled_indices,
                   context_indices,
                   query_indices,
                   real_lap,
                   real_adj,
                   real_ev,
                   test_mode=0):
        """
        raw_data: [B, n_samples, raw_dim] (raw_dim=3)
        labels:   [B, n_samples] (per–node labels)
        real_lap: ground–truth Laplacian, shape [B, n_samples, n_samples]
        real_ev:  ground–truth eigenvectors from real_lap, shape [B, n_samples, pe_dim]
        """
        # real_ev_norm = real_ev / (torch.norm(real_ev, p=2, dim=2, keepdim=True) + 1e-8)
        # import pdb
        # pdb.set_trace()
        B = raw_data.size(0)
        n = self.n_samples
        
        # Forward pass with requested ground truth components
        if test_mode == 0:
            # Pure prediction: no ground truth
            Z_lap_out, Z_pe_out = self.forward(raw_data)
        elif test_mode == 1:
            # Use all ground truth for ICL evaluation
            Z_lap_out, Z_pe_out = self.forward(
                raw_data, real_lap=real_lap, real_adj=real_adj
            )
        elif test_mode == 2:
            # Use ground truth Laplacian only
            Z_lap_out, Z_pe_out = self.forward(raw_data, real_lap=real_lap)
        elif test_mode == 3:
            # Use all ground truth for debugging
            Z_lap_out, Z_pe_out = self.forward(
                raw_data, real_lap=real_lap, real_adj=real_adj, real_ev=real_ev
            )
        elif test_mode == 4:
            # Use ground truth adjacency and eigenvectors
            Z_lap_out, Z_pe_out = self.forward(
                raw_data, real_adj=real_adj, real_ev=real_ev
            )
        elif test_mode == 5:
            # Use ground truth Laplacian and eigenvectors
            Z_lap_out, Z_pe_out = self.forward(
                raw_data, real_lap=real_lap, real_ev=real_ev
            )
        elif test_mode == 6:
            # Use ground truth adjacency and Laplacian
            Z_lap_out, Z_pe_out = self.forward(
                raw_data, real_lap=real_lap, real_adj=real_adj
            )
        elif test_mode == 7:
            # Alternate: ground truth adjacency and eigenvectors
            Z_lap_out, Z_pe_out = self.forward(
                raw_data, real_adj=real_adj, real_ev=real_ev
            )
        elif test_mode == 8:
            # Use ground truth adjacency only
            Z_lap_out, Z_pe_out = self.forward(raw_data, real_adj=real_adj)
        elif test_mode == 9:
            # Use ground truth eigenvectors only
            Z_lap_out, Z_pe_out = self.forward(raw_data, real_ev=real_ev)
        else:
            raise ValueError(f"Invalid test_mode: {test_mode}")


        # Forward pass
        # Z_lap_out, Z_pe_out = self.forward(raw_data)
        
        # extract the predicted Laplacian from columns [n : 2*n]
        pred_lap = Z_lap_out[:, :, self.model_dim:self.model_dim +  n]  # shape [B, n, n]
        
        # The predicted eigenvectors (PE) come from the PE model output (last pe_dim channels)
        pred_ev = Z_pe_out[:, :, -self.pe_dim:]
        
        # Lap Loss: compare the predicted Laplacian to the ground-truth Laplacian.
        lap_loss = torch.mean(torch.sqrt(torch.sum((pred_lap - real_lap) ** 2, dim=[1,2]) + 1e-8))
        
        # PE Loss: compute a sign-invariant L2 loss between predicted and ground-truth eigenvectors.
        pred_ev_norm = pred_ev / (torch.norm(pred_ev, p=2, dim=2, keepdim=True) + 1e-8)
        real_ev_norm = real_ev / (torch.linalg.norm(real_ev, dim=2, keepdim=True) + 1e-10)
        # real_ev_norm = real_ev / (torch.norm(real_ev, p=2, dim=2, keepdim=True) + 1e-8)
        # pred_ev_norm = real_ev_norm =real_ev.detach()
        diff_pos = torch.norm(pred_ev_norm - real_ev_norm, p=2, dim=2) ** 2
        diff_neg = torch.norm(-pred_ev_norm - real_ev_norm, p=2, dim=2) ** 2
        pe_loss = torch.mean(torch.min(diff_pos, diff_neg))
        
        # pred_ev_norm = real_ev_norm
        if (self.icl_weight<=0):
            icl_query_loss = 0 * pe_loss
            icl_query_acc = 0 * pe_loss
        else:
            # if self.classifier_type in ['rkhs', 'logistic', 'both']:
            #     batch_size = pred_ev_norm.shape[0]
            #     batch_lr_accs = []
            #     batch_rkhs_accs = []
            #     lr_accuracies = []
            #     rkhs_accuracies = []
            #     for b in range(batch_size):
            #         train_indices = context_indices[b].detach().cpu()
            #         test_indices = query_indices[b].detach().cpu()
                    
            #         # Get embeddings (predicted eigenvectors) and normalize
            #         embed_norm = real_ev_norm[b].detach().cpu()
            #         embed_norm = embed_norm / (torch.linalg.norm(embed_norm, dim=1, keepdim=True) + 1e-10)
                    
            #         # Get labels
            #         label_batch = labels[b].detach().cpu()
                    
            #         # Prepare training and test data
            #         X_train = embed_norm[train_indices].float()
            #         y_train = label_batch[train_indices].float()
            #         X_test = embed_norm[test_indices].float()
            #         y_test = label_batch[test_indices].float()
                    
            #         # Train and evaluate classifiers based on type
            #         if self.classifier_type in ['logistic', 'both']:
            #             lr_acc = train_logistic_regression(X_train, y_train, X_test, y_test, device='cpu')
            #             lr_accuracies.append(lr_acc)
                    
            #         if self.classifier_type in ['rkhs', 'both']:
            #             rkhs_acc = train_rkhs_classifier(X_train, y_train, X_test, y_test, device='cpu')
            #             rkhs_accuracies.append(rkhs_acc)
            #         # break
            #     # import pdb
            #     # pdb.set_trace()
            #     # Calculate and store average accuracies
            #     avg_lr_acc = sum(lr_accuracies) / len(lr_accuracies)
            #     avg_rkhs_acc = sum(rkhs_accuracies) / len(rkhs_accuracies)
                
            #     print(f"Epoch : Avg LR Acc = {avg_lr_acc:.4f}, Avg RKHS Acc = {avg_rkhs_acc:.4f}")

            # ICL Loss: feed the normalized predicted eigenvectors to the ICL module.
            icl_total_loss, _, icl_query_loss, icl_query_acc, _ = \
                self.icl_tf.train_step(
                    pe_features=pred_ev_norm,
                    labels=labels,
                    labeled_indices=labeled_indices,
                    context_indices=context_indices,
                    query_indices=query_indices
                )
            # import pdb
            # pdb.set_trace()
        
        total_loss = (self.lap_weight * lap_loss +
                      self.pe_weight  * pe_loss  +
                      self.icl_weight * icl_query_loss)
        
        return total_loss, lap_loss, pe_loss, icl_query_loss, icl_query_acc

    def test_classifier(self,
                   pe_features,
                   labels,
                   labeled_indices,
                   context_indices,
                   query_indices):
        """
        raw_data: [B, n_samples, raw_dim] (raw_dim=3)
        labels:   [B, n_samples] (per–node labels)
        real_lap: ground–truth Laplacian, shape [B, n_samples, n_samples]
        real_ev:  ground–truth eigenvectors from real_lap, shape [B, n_samples, pe_dim]
        """
        with torch.no_grad():
            if self.classifier_type in ['rkhs', 'logistic', 'both']:
                batch_size = pe_features.shape[0]
                batch_lr_accs = []
                batch_rkhs_accs = []
                lr_accuracies = []
                rkhs_accuracies = []
                pe_features = pe_features.detach().cpu()
                for b in range(batch_size):
                    train_indices = context_indices[b].detach().cpu()
                    test_indices = query_indices[b].detach().cpu()
                    
                    # Get embeddings (predicted eigenvectors) and normalize
                    embed_norm = pe_features[b].detach().cpu()
                    embed_norm = embed_norm / (torch.linalg.norm(embed_norm, dim=1, keepdim=True) + 1e-10)
                    
                    # Get labels
                    label_batch = labels[b].detach().cpu()
                    
                    # Prepare training and test data
                    X_train = embed_norm[train_indices].float()
                    y_train = label_batch[train_indices].float()
                    X_test = embed_norm[test_indices].float()
                    y_test = label_batch[test_indices].float()
                    
                    # Train and evaluate classifiers based on type
                    if self.classifier_type in ['logistic', 'both']:
                        lr_acc = train_logistic_regression(X_train, y_train, X_test, y_test, device='cpu')
                        lr_accuracies.append(lr_acc)
                    
                    if self.classifier_type in ['rkhs', 'both']:
                        rkhs_acc = train_rkhs_classifier(X_train, y_train, X_test, y_test, device='cpu')
                        rkhs_accuracies.append(rkhs_acc)
                    # break
                # import pdb
                # pdb.set_trace()
                # Calculate and store average accuracies
                avg_lr_acc = sum(lr_accuracies) / len(lr_accuracies)
                avg_rkhs_acc = sum(rkhs_accuracies) / len(rkhs_accuracies)
            
            return avg_lr_acc, avg_rkhs_acc

    def test_step(self,
                   raw_data,
                   labels,
                   labeled_indices,
                   context_indices,
                   query_indices,
                   real_lap,
                   real_adj,
                   real_ev,
                   test_mode=0):
        """
        raw_data: [B, n_samples, raw_dim] (raw_dim=3)
        labels:   [B, n_samples] (per–node labels)
        real_lap: ground–truth Laplacian, shape [B, n_samples, n_samples]
        real_ev:  ground–truth eigenvectors from real_lap, shape [B, n_samples, pe_dim]
        """
        B = raw_data.size(0)
        n = self.n_samples
        
        # Forward pass with requested ground truth components
        if test_mode == 0:
            # Pure prediction: no ground truth
            Z_lap_out, Z_pe_out = self.forward(raw_data)
        elif test_mode == 1:
            # Use all ground truth for ICL evaluation
            Z_lap_out, Z_pe_out = self.forward(
                raw_data, real_lap=real_lap, real_adj=real_adj, real_ev=real_ev
            )
        elif test_mode == 2:
            # Use ground truth Laplacian only
            Z_lap_out, Z_pe_out = self.forward(raw_data, real_lap=real_lap)
        elif test_mode == 3:
            # Use all ground truth for debugging
            Z_lap_out, Z_pe_out = self.forward(
                raw_data, real_lap=real_lap, real_adj=real_adj, real_ev=real_ev
            )
        elif test_mode == 4:
            # Use ground truth adjacency and eigenvectors
            Z_lap_out, Z_pe_out = self.forward(
                raw_data, real_adj=real_adj, real_ev=real_ev
            )
        elif test_mode == 5:
            # Use ground truth Laplacian and eigenvectors
            Z_lap_out, Z_pe_out = self.forward(
                raw_data, real_lap=real_lap, real_ev=real_ev
            )
        elif test_mode == 6:
            # Use ground truth adjacency and Laplacian
            Z_lap_out, Z_pe_out = self.forward(
                raw_data, real_lap=real_lap, real_adj=real_adj
            )
        elif test_mode == 7:
            # Alternate: ground truth adjacency and eigenvectors
            Z_lap_out, Z_pe_out = self.forward(
                raw_data, real_adj=real_adj, real_ev=real_ev
            )
        elif test_mode == 8:
            # Use ground truth adjacency only
            Z_lap_out, Z_pe_out = self.forward(raw_data, real_adj=real_adj)
        elif test_mode == 9:
            # Use ground truth eigenvectors only
            Z_lap_out, Z_pe_out = self.forward(raw_data, real_ev=real_ev)
        else:
            raise ValueError(f"Invalid test_mode: {test_mode}")


        # Forward pass
        # Z_lap_out, Z_pe_out = self.forward(raw_data)
        
        # extract the predicted Laplacian from columns [n : 2*n]
        pred_lap = Z_lap_out[:, :,self.model_dim:self.model_dim +  n]  # shape [B, n, n]
        
        # The predicted eigenvectors (PE) come from the PE model output (last pe_dim channels)
        pred_ev = Z_pe_out[:, :, -self.pe_dim:]
        
        # Lap Loss: compare the predicted Laplacian to the ground-truth Laplacian.
        lap_loss = torch.mean(torch.sqrt(torch.sum((pred_lap - real_lap) ** 2, dim=[1,2]) + 1e-8))
        
        # PE Loss: compute a sign-invariant L2 loss between predicted and ground-truth eigenvectors.
        pred_ev_norm = pred_ev / (torch.norm(pred_ev, p=2, dim=2, keepdim=True) + 1e-8)
        real_ev_norm = real_ev / (torch.norm(real_ev, p=2, dim=2, keepdim=True) + 1e-8)
        diff_pos = torch.norm(pred_ev_norm - real_ev_norm, p=2, dim=2) ** 2
        diff_neg = torch.norm(-pred_ev_norm - real_ev_norm, p=2, dim=2) ** 2
        pe_loss = torch.mean(torch.min(diff_pos, diff_neg))
        if (self.icl_weight<=0):
            icl_query_loss = 0 * pe_loss
            icl_query_acc = 0 * pe_loss
        else:
            # ICL Loss: feed the normalized predicted eigenvectors to the ICL module.
            icl_total_loss, _, icl_query_loss, icl_query_acc, _ = \
                self.icl_tf.train_step(
                    pe_features=pred_ev_norm,
                    labels=labels,
                    labeled_indices=labeled_indices,
                    context_indices=context_indices,
                    query_indices=query_indices
                )
        
        total_loss = (self.lap_weight * lap_loss +
                      self.pe_weight  * pe_loss  +
                      self.icl_weight * icl_query_loss)
        
        return total_loss, lap_loss, pe_loss, icl_query_loss, icl_query_acc, Z_lap_out, Z_pe_out



    def save_model(self, path_prefix):
        """
        Save all component models with prefix
        """
        # Save the complete end-to-end model
        full_model_path = f"{path_prefix}_complete.pth"
        
        # Save individual components as complete models
        lap_path = f"{path_prefix}_lap.pth"
        pe_path = f"{path_prefix}_pe.pth"
        icl_path = f"{path_prefix}_icl.pth"
        
        torch.save(self.lap_model, lap_path)
        torch.save(self.pe_model, pe_path)
        torch.save(self.icl_tf, icl_path)
        
        # Save config
        full_path = f"{path_prefix}_full.pth"
        model_config = {
            'n_samples': self.n_samples,
            'raw_dim': self.raw_dim,
            'pe_dim': self.pe_dim,
            'n_categories': self.n_categories,
            'lap_weight': self.lap_weight,
            'pe_weight': self.pe_weight,
            'icl_weight': self.icl_weight
        }
        torch.save(model_config, full_path)
        
        print(f"End-to-end model saved with prefix: {path_prefix}")
        return True
    def load_full_model(self, path_prefix, map_location=None):
        """
        Load complete model
        
        Args:
            path_prefix (str): Path prefix for the model files
            map_location: Optional device mapping for torch.load
            
        Returns:
            The loaded model or None if loading failed
        """
        # Try both naming conventions
        complete_paths = [
            f"{path_prefix}_complete.pth",
            f"{path_prefix}_full.pth"
        ]
        
        if map_location is None:
            map_location = self.device
        
        for complete_path in complete_paths:
            if os.path.exists(complete_path):
                try:
                    model = torch.load(complete_path, map_location=map_location)
                    print(f"Complete model loaded from {complete_path}")
                    return model
                except Exception as e:
                    print(f"Error loading complete model from {complete_path}: {e}")
        
        print("No valid complete model file found.")
        return None

    def load_model(self, path_prefix, map_location=None):
        """
        Load all component models from the given path prefix
        
        Args:
            path_prefix (str): Path prefix for the model files
            map_location: Optional device mapping for torch.load
            
        Returns:
            bool: True if all components were loaded successfully, False otherwise
        """
        if map_location is None:
            map_location = self.device
        
        # First try to load as a complete model
        complete_model = self.load_full_model(path_prefix, map_location)
        if complete_model is not None:
            # Replace self with the loaded complete model
            import pdb
            # pdb.set_trace()
            # Copy all attributes from the loaded model to self
            try:
                for key, value in complete_model.__dict__.items():
                    setattr(self, key, value)
            except:
                for key, value in complete_model.items():
                    setattr(self, key, value)
            # return True
        
        # If complete model loading failed, try loading individual components
        lap_path = f"{path_prefix}_lap.pth"
        pe_path = f"{path_prefix}_pe.pth"
        icl_path = f"{path_prefix}_icl.pth"
        config_paths = [
            f"{path_prefix}_full.pth",
            f"{path_prefix}_config.pth"
        ]
        
        success = True
        
        # Try to load model config
        config_loaded = False
        for config_path in config_paths:
            if os.path.exists(config_path) and not config_loaded:
                try:
                    model_config = torch.load(config_path, map_location=map_location)
                    # Check if it's a dictionary or a model
                    if isinstance(model_config, dict):
                        # Update config parameters from dictionary
                        for key, value in model_config.items():
                            if hasattr(self, key):
                                setattr(self, key, value)
                    else:
                        # It's a model object, extract its configuration attributes
                        for key, value in model_config.__dict__.items():
                            if hasattr(self, key) and key not in ['lap_model', 'pe_model', 'icl_tf']:
                                setattr(self, key, value)
                    
                    print(f"Model config loaded from {config_path}")
                    config_loaded = True
                except Exception as e:
                    print(f"Error loading model config from {config_path}: {e}")
        
        # Load individual components
        # Try loading with different parameter combinations
        load_options = [
            {'weights_only': 'False'},
            {'weights_only': False},
            {}  # No extra parameters
        ]
        
        # Load Laplacian model
        lap_loaded = False
        for opts in load_options:
            if not lap_loaded and os.path.exists(lap_path):
                try:
                    self.lap_model = torch.load(lap_path, map_location=map_location, **opts)
                    print(f"Laplacian model loaded from {lap_path}")
                    lap_loaded = True
                    break
                except Exception as e:
                    if opts:
                        # Only print error for the last attempt
                        continue
                    print(f"Error loading Laplacian model from {lap_path}: {e}")
                    success = False
        
        # Load PE model
        pe_loaded = False
        for opts in load_options:
            if not pe_loaded and os.path.exists(pe_path):
                try:
                    self.pe_model = torch.load(pe_path, map_location=map_location, **opts)
                    print(f"PE model loaded from {pe_path}")
                    pe_loaded = True
                    break
                except Exception as e:
                    if opts:
                        # Only print error for the last attempt
                        continue
                    print(f"Error loading PE model from {pe_path}: {e}")
                    success = False
        
        # Load ICL model
        icl_loaded = False
        for opts in load_options:
            if not icl_loaded and os.path.exists(icl_path):
                try:
                    self.icl_tf = torch.load(icl_path, map_location=map_location, **opts)
                    print(f"ICL model loaded from {icl_path}")
                    icl_loaded = True
                    break
                except Exception as e:
                    if opts:
                        # Only print error for the last attempt
                        continue
                    print(f"Error loading ICL model from {icl_path}: {e}")
                    success = False
        
        return success

    def load_lap_model(self, path_prefix, map_location=None):
        """
        Load Laplacian model component
        
        Args:
            path_prefix (str): Path prefix for the model files
            map_location: Optional device mapping for torch.load
            
        Returns:
            bool: True if loading was successful, False otherwise
        """
        if map_location is None:
            map_location = self.device
        
        lap_path = f"{path_prefix}_lap.pth"
        
        if not os.path.exists(lap_path):
            print(f"Laplacian model file not found: {lap_path}")
            return False
        
        # Try loading with different parameter combinations
        load_options = [
            {'weights_only': 'False'},
            {'weights_only': False},
            {}  # No extra parameters
        ]
        
        for opts in load_options:
            try:
                self.lap_model = torch.load(lap_path, map_location=map_location, **opts)
                print(f"Laplacian model loaded from {lap_path}")
                return True
            except Exception as e:
                if opts == {}:  # Only print error on last attempt
                    print(f"Error loading Laplacian model from {lap_path}: {e}")
        
        return False

    def load_pe_model(self, path_prefix, map_location=None):
        """
        Load PE model component
        
        Args:
            path_prefix (str): Path prefix for the model files
            map_location: Optional device mapping for torch.load
            
        Returns:
            bool: True if loading was successful, False otherwise
        """
        if map_location is None:
            map_location = self.device
        
        pe_path = f"{path_prefix}_pe.pth"
        
        if not os.path.exists(pe_path):
            print(f"PE model file not found: {pe_path}")
            return False
        
        # Try loading with different parameter combinations
        load_options = [
            {'weights_only': 'False'},
            {'weights_only': False},
            {}  # No extra parameters
        ]
        
        for opts in load_options:
            try:
                self.pe_model = torch.load(pe_path, map_location=map_location, **opts)
                print(f"PE model loaded from {pe_path}")
                return True
            except Exception as e:
                if opts == {}:  # Only print error on last attempt
                    print(f"Error loading PE model from {pe_path}: {e}")
        
        return False

    def load_icl_tf(self, path_prefix, map_location=None):
        """
        Load ICL transformer component
        
        Args:
            path_prefix (str): Path prefix for the model files
            map_location: Optional device mapping for torch.load
            
        Returns:
            bool: True if loading was successful, False otherwise
        """
        if map_location is None:
            map_location = self.device
        
        icl_path = f"{path_prefix}_icl.pth"
        
        if not os.path.exists(icl_path):
            print(f"ICL model file not found: {icl_path}")
            return False
        
        # Try loading with different parameter combinations
        load_options = [
            {'weights_only': 'False'},
            {'weights_only': False},
            {}  # No extra parameters
        ]
        
        for opts in load_options:
            try:
                self.icl_tf = torch.load(icl_path, map_location=map_location, **opts)
                print(f"ICL model loaded from {icl_path}")
                return True
            except Exception as e:
                if opts == {}:  # Only print error on last attempt
                    print(f"Error loading ICL model from {icl_path}: {e}")
        
        return False

# class EndToEndLapPEICLTransformer(nn.Module):
#     """
#     End-to-end model that combines Laplacian prediction, 
#     positional encoding generation, and in-context learning.
#     """
#     def __init__(self,
#                  n_samples=100,
#                  raw_dim=3,  # expecting 3D input
#                  # Lap model hyperparameters:
#                  lap_n_layer=4, lap_n_head=2, lap_var=0.1,
#                  # PE model hyperparameters:
#                  pe_n_layer=6, pe_n_head=4, pe_var=0.1,
#                  # ICL hyperparameters:
#                  n_layer_icl=2, kernel='linear', n_categories=2, pe_dim=4,
#                  # Loss weights:
#                  lap_weight=1.0,
#                  pe_weight=1.0,
#                  icl_weight=1.0,
#                  # Device:
#                  device=None):
#         super().__init__()
        
#         if device is None:
#             self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         else:
#             self.device = device
            
#         self.n_samples = n_samples
#         self.raw_dim = raw_dim  
#         self.pe_dim = pe_dim
#         self.n_categories = n_categories
        
#         # 1) Laplacian predictor (RBF–activated transformer)
#         self.lap_model = Transformer_RBF(
#             n_layer=lap_n_layer,
#             n_head=lap_n_head,
#             n=n_samples,
#             d=n_samples,  # d is set to n_samples as in its training
#             k=pe_dim,     # extra feature dimension
#             var=lap_var,
#             device=self.device
#         )
        
#         # 2) PE predictor (Transformer_E)
#         self.pe_model = Transformer_E(
#             n_layer=pe_n_layer,
#             n_head=pe_n_head,
#             n=n_samples,
#             d=n_samples,
#             k=pe_dim,
#             var=pe_var,
#             device=self.device
#         )
        
#         # 3) In-Context Classifier
#         self.icl_tf = InContextClassifier(
#             n_layers=n_layer_icl,
#             n_categories=n_categories,
#             kernel=kernel,
#             pe_dim=pe_dim,
#             device=self.device
#         )
        
#         self.lap_weight = lap_weight
#         self.pe_weight = pe_weight
#         self.icl_weight = icl_weight
        
#     def forward(self, raw_data, real_lap=None, real_adj=None, real_ev=None):
#         """
#         Forward pass through the end-to-end model.
        
#         Args:
#             raw_data: Raw point coordinates [B, n_samples, raw_dim]
#             real_lap: Optional ground truth Laplacian to use instead of predicted
#             real_adj: Optional ground truth adjacency matrix
#             real_ev: Optional ground truth eigenvectors
            
#         Returns:
#             Z_lap_out: Output from Laplacian transformer
#             Z_pe_out: Output from PE transformer
#         """
#         B = raw_data.size(0)
#         n = self.n_samples
#         d_model = 2 * n + self.pe_dim  # total input dim expected by lap_model and pe_model
        
#         # Build the input for the Laplacian predictor
#         Z_lap_in = torch.zeros(B, n, d_model, device=self.device)
#         Z_lap_in[:, :, :self.raw_dim] = raw_data
        
#         # Get the output from the laplacian predictor
#         Z_lap_out = self.lap_model(Z_lap_in)
        
#         # Optionally replace predicted values with ground truth
#         if real_lap is not None:
#             Z_lap_out[:, :, n:2*n] = real_lap  # shape [B, n, n]
#         if real_adj is not None:
#             Z_lap_out[:, :, 0*n:1*n] = real_adj
#         if real_ev is not None:
#             Z_lap_out[:, :, 2*n:] = real_ev

#         # Feed Z_lap_out to the PE model
#         Z_pe_out = self.pe_model(Z_lap_out)
        
#         return Z_lap_out, Z_pe_out

#     def train_step(self,
#                    raw_data,
#                    labels,
#                    labeled_indices,
#                    context_indices,
#                    query_indices,
#                    real_lap,
#                    real_adj,
#                    real_ev,
#                    test_mode=0):
#         """
#         Training step for the end-to-end model with different test modes.
        
#         Args:
#             raw_data: [B, n_samples, raw_dim] Raw coordinate data
#             labels: [B, n_samples] Node labels
#             labeled_indices: [B, n_labeled] Indices of labeled nodes
#             context_indices: [B, context_size] Indices of context nodes
#             query_indices: [B, query_size] Indices of query nodes
#             real_lap: [B, n_samples, n_samples] Ground truth Laplacian
#             real_adj: [B, n_samples, n_samples] Ground truth adjacency
#             real_ev: [B, n_samples, pe_dim] Ground truth eigenvectors
#             test_mode: Integer flag determining how to use ground truth data
            
#         Test modes:
#             0: No ground truth, pure prediction  (default)
#             1: Use all ground truth for pure ICL evaluation
#             2: Use ground truth Laplacian only
#             3: Use all ground truth for debugging
#             4: Use ground truth adjacency and eigenvectors
#             5: Use ground truth Laplacian and eigenvectors
#             6: Use ground truth adjacency and Laplacian
#             7: Use ground truth adjacency and eigenvectors (alternate)
#             8: Use ground truth adjacency only
#             9: Use ground truth eigenvectors only
#         """
#         B = raw_data.size(0)
#         n = self.n_samples
        
#         # Forward pass with requested ground truth components
#         if test_mode == 0:
#             # Pure prediction: no ground truth
#             Z_lap_out, Z_pe_out = self.forward(raw_data)
#         elif test_mode == 1:
#             # Use all ground truth for ICL evaluation
#             Z_lap_out, Z_pe_out = self.forward(
#                 raw_data, real_lap=real_lap, real_adj=real_adj, real_ev=real_ev
#             )
#         elif test_mode == 2:
#             # Use ground truth Laplacian only
#             Z_lap_out, Z_pe_out = self.forward(raw_data, real_lap=real_lap)
#         elif test_mode == 3:
#             # Use all ground truth for debugging
#             Z_lap_out, Z_pe_out = self.forward(
#                 raw_data, real_lap=real_lap, real_adj=real_adj, real_ev=real_ev
#             )
#         elif test_mode == 4:
#             # Use ground truth adjacency and eigenvectors
#             Z_lap_out, Z_pe_out = self.forward(
#                 raw_data, real_adj=real_adj, real_ev=real_ev
#             )
#         elif test_mode == 5:
#             # Use ground truth Laplacian and eigenvectors
#             Z_lap_out, Z_pe_out = self.forward(
#                 raw_data, real_lap=real_lap, real_ev=real_ev
#             )
#         elif test_mode == 6:
#             # Use ground truth adjacency and Laplacian
#             Z_lap_out, Z_pe_out = self.forward(
#                 raw_data, real_lap=real_lap, real_adj=real_adj
#             )
#         elif test_mode == 7:
#             # Alternate: ground truth adjacency and eigenvectors
#             Z_lap_out, Z_pe_out = self.forward(
#                 raw_data, real_adj=real_adj, real_ev=real_ev
#             )
#         elif test_mode == 8:
#             # Use ground truth adjacency only
#             Z_lap_out, Z_pe_out = self.forward(raw_data, real_adj=real_adj)
#         elif test_mode == 9:
#             # Use ground truth eigenvectors only
#             Z_lap_out, Z_pe_out = self.forward(raw_data, real_ev=real_ev)
#         else:
#             raise ValueError(f"Invalid test_mode: {test_mode}")
            
#         # Extract components from outputs
#         pred_lap = Z_lap_out[:, :, n:2*n]  # shape [B, n, n]
#         pred_ev = Z_pe_out[:, :, -self.pe_dim:]  # shape [B, n, pe_dim]
        
#         # Lap Loss: compare the predicted Laplacian to the ground-truth Laplacian
#         lap_loss = torch.mean(torch.sqrt(torch.sum((pred_lap - real_lap) ** 2, dim=[1,2]) + 1e-8))
        
#         # PE Loss: compute a sign-invariant L2 loss between predicted and ground-truth eigenvectors
#         pred_ev_norm = pred_ev / (torch.norm(pred_ev, p=2, dim=2, keepdim=True) + 1e-8)
#         real_ev_norm = real_ev / (torch.norm(real_ev, p=2, dim=2, keepdim=True) + 1e-8)
#         diff_pos = torch.norm(pred_ev_norm - real_ev_norm, p=2, dim=2) ** 2
#         diff_neg = torch.norm(-pred_ev_norm - real_ev_norm, p=2, dim=2) ** 2
#         pe_loss = torch.mean(torch.min(diff_pos, diff_neg))
#         import pdb
#         # pdb.set_trace()
#         test = 1
#         # ICL Loss: feed the normalized predicted eigenvectors to the ICL module
#         if test == 1:  # 或其他你想保存/加载变量的条件
#             real_ev_norm, labels, labeled_indices, context_indices, query_indices = save_or_load_variables(
#                 real_ev_norm, labels, labeled_indices, context_indices, query_indices
#             )
#         icl_total_loss, _, icl_query_loss, icl_query_acc, _ = self.icl_tf.train_step(
#             pe_features=real_ev_norm,
#             labels=labels,
#             labeled_indices=labeled_indices,
#             context_indices=context_indices,
#             query_indices=query_indices
#         )
        
#         # Combine losses with weights
#         total_loss = (self.lap_weight * lap_loss +
#                      self.pe_weight * pe_loss +
#                      self.icl_weight * icl_query_loss)
                     
#         return total_loss, lap_loss, pe_loss, icl_query_loss, icl_query_acc

#     def save_model(self, path_prefix):
#         """
#         Save all component models with prefix
#         """
#         lap_path = f"{path_prefix}_lap.pth"
#         pe_path = f"{path_prefix}_pe.pth"
#         icl_path = f"{path_prefix}_icl.pth"
        
#         # Save individual components
#         torch.save(self.lap_model.state_dict(), lap_path)
#         torch.save(self.pe_model.state_dict(), pe_path)
#         torch.save(self.icl_tf.state_dict(), icl_path)
        
#         # Save full model config
#         full_path = f"{path_prefix}_full.pth"
#         model_config = {
#             'n_samples': self.n_samples,
#             'raw_dim': self.raw_dim,
#             'pe_dim': self.pe_dim,
#             'n_categories': self.n_categories,
#             'lap_weight': self.lap_weight,
#             'pe_weight': self.pe_weight,
#             'icl_weight': self.icl_weight
#         }
#         torch.save(model_config, full_path)
        
#         print(f"End-to-end model saved with prefix: {path_prefix}")
#         return True
        
#     def load_model(self, path_prefix, map_location=None):
#         """
#         Load all component models with prefix
#         """
#         if map_location is None:
#             map_location = self.device
            
#         lap_path = f"{path_prefix}_lap.pth"
#         pe_path = f"{path_prefix}_pe.pth"
#         icl_path = f"{path_prefix}_icl.pth"
#         full_path = f"{path_prefix}_full.pth"
        
#         success = True
        
#         # Try to load full model config
#         if os.path.exists(full_path):
#             try:
#                 model_config = torch.load(full_path, map_location=map_location)
#                 # Update config parameters
#                 for key, value in model_config.items():
#                     if hasattr(self, key):
#                         setattr(self, key, value)
#                 print(f"Model config loaded from {full_path}")
#             except Exception as e:
#                 print(f"Error loading model config from {full_path}: {e}")
#                 success = False
        
#         # Load individual components
#         try:
#             self.lap_model.load_state_dict(torch.load(lap_path, map_location=map_location))
#             print(f"Laplacian model loaded from {lap_path}")
#         except Exception as e:
#             print(f"Error loading Laplacian model from {lap_path}: {e}")
#             success = False
            
#         try:
#             self.pe_model.load_state_dict(torch.load(pe_path, map_location=map_location))
#             print(f"PE model loaded from {pe_path}")
#         except Exception as e:
#             print(f"Error loading PE model from {pe_path}: {e}")
#             success = False
            
#         try:
#             self.icl_tf.load_state_dict(torch.load(icl_path, map_location=map_location))
#             print(f"ICL model loaded from {icl_path}")
#         except Exception as e:
#             print(f"Error loading ICL model from {icl_path}: {e}")
#             success = False
            
#         return success


class JointPEICLTransformer(nn.Module):
    """
    Joint model combining Positional Encoding (PE) and In-Context Learning (ICL).
    This model assumes Laplacian is precomputed or given.
    """
    def __init__(self, 
                n_layer_pe, 
                n_head_pe, 
                n, 
                d, 
                k, 
                var, 
                n_layer_icl=2, 
                n_categories=2, 
                kernel='linear', 
                pe_dim=4, 
                pe_weight=1.0, 
                icl_weight=1.0, 
                device=None):
        super().__init__()

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
            
        self.n_layer_pe = n_layer_pe
        self.n_head_pe = n_head_pe
        self.n = n
        self.d = d
        self.k = k
        self.var = var
        self.n_layer_icl = n_layer_icl
        self.n_categories = n_categories
        self.kernel = kernel
        self.pe_dim = pe_dim
        self.pe_weight = pe_weight
        self.icl_weight = icl_weight

        # PE transformer
        self.pe_tf = Transformer_E(
            n_layer_pe, n_head_pe, n, d, k, var, device=self.device
        )
        
        # ICL classifier
        self.icl_tf = InContextClassifier(
            n_layers=n_layer_icl, 
            n_categories=n_categories, 
            kernel=kernel, 
            pe_dim=pe_dim,
            device=self.device
        )

    def train_step(self, Z, labels=None, labeled_indices=None, context_indices=None, query_indices=None):
        """
        Training step for the joint PE-ICL model.
        
        Args:
            Z: Input tensor with Laplacian and other data
            labels: Node labels
            labeled_indices: Indices of labeled nodes
            context_indices: Indices of context nodes
            query_indices: Indices of query nodes
            
        Returns:
            total_loss: Combined loss
            pe_loss: PE loss component
            icl_query_loss: ICL loss component
            icl_query_accuracy: Query accuracy
            icl_query_pred_labels: Predicted labels
        """
        # Get predicted embeddings from PE transformer
        output = self.pe_tf(Z)
        predicted_ev = output[:, :, -self.pe_dim:]  # [batch_size, n_samples, pe_dim]
        
        # Normalize predicted embedding
        predicted_ev = predicted_ev / (torch.linalg.norm(predicted_ev, dim=1, keepdims=True) + 1e-10)
        pe_features = predicted_ev.to(self.device)

        # Get predictions from ICL transformer
        icl_total_loss, icl_context_loss, icl_query_loss, icl_query_accuracy, icl_query_pred_labels = self.icl_tf.train_step(
            pe_features,
            labels=labels,
            labeled_indices=labeled_indices,
            context_indices=context_indices,
            query_indices=query_indices
        )

        # Calculate PE loss
        n = Z.shape[1]
        lap = Z[:, :, :n]
        eigenvals, target = torch.linalg.eigh(lap)
        target = target.real

        # Get appropriate eigenvectors from target
        target_ev = target[:, :, :self.pe_dim]
        
        # Normalize eigenvectors
        target_ev = target_ev / target_ev.norm(p=2, dim=1)[:, None, :]
        
        # Compute PE loss (sign-invariant)
        loss_pos = ((predicted_ev - target_ev).norm(p=2, dim=[1]) ** 2)
        loss_neg = ((-predicted_ev - target_ev).norm(p=2, dim=[1]) ** 2)
        pe_loss = torch.minimum(loss_pos, loss_neg).sum(dim=1).mean()
        
        # Combine losses with weights
        total_loss = self.pe_weight * pe_loss + self.icl_weight * icl_query_loss

        return total_loss, pe_loss, icl_query_loss, icl_query_accuracy, icl_query_pred_labels
        
    def save_model(self, path_prefix):
        """
        Save component models with prefix
        """
        pe_path = f"{path_prefix}_pe.pth"
        icl_path = f"{path_prefix}_icl.pth"
        
        # Save individual components
        torch.save(self.pe_tf.state_dict(), pe_path)
        torch.save(self.icl_tf.state_dict(), icl_path)
        
        # Save full model config
        full_path = f"{path_prefix}_full.pth"
        model_config = {
            'n_layer_pe': self.n_layer_pe,
            'n_head_pe': self.n_head_pe,
            'n': self.n,
            'd': self.d,
            'k': self.k,
            'var': self.var,
            'n_layer_icl': self.n_layer_icl,
            'n_categories': self.n_categories,
            'kernel': self.kernel,
            'pe_dim': self.pe_dim,
            'pe_weight': self.pe_weight,
            'icl_weight': self.icl_weight
        }
        torch.save(model_config, full_path)
        
        print(f"Joint PE-ICL model saved with prefix: {path_prefix}")
        return True
        
    def load_model(self, path_prefix, map_location=None):
        """
        Load component models with prefix
        """
        if map_location is None:
            map_location = self.device
            
        pe_path = f"{path_prefix}_pe.pth"
        icl_path = f"{path_prefix}_icl.pth"
        full_path = f"{path_prefix}_full.pth"
        
        success = True
        
        # Try to load full model config
        if os.path.exists(full_path):
            try:
                model_config = torch.load(full_path, map_location=map_location)
                # Update config parameters
                for key, value in model_config.items():
                    if hasattr(self, key):
                        setattr(self, key, value)
                print(f"Model config loaded from {full_path}")
            except Exception as e:
                print(f"Error loading model config from {full_path}: {e}")
                success = False
            
        # Load individual components
        try:
            self.pe_tf.load_state_dict(torch.load(pe_path, map_location=map_location))
            print(f"PE model loaded from {pe_path}")
        except Exception as e:
            print(f"Error loading PE model from {pe_path}: {e}")
            success = False
            
        try:
            self.icl_tf.load_state_dict(torch.load(icl_path, map_location=map_location))
            print(f"ICL model loaded from {icl_path}")
        except Exception as e:
            print(f"Error loading ICL model from {icl_path}: {e}")
            success = False
            
        return success