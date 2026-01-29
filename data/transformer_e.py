import torch
from torch import nn
import torch.nn.functional as F

try:
    from .transformer_base import TransformerBase
except:
    # 假设 TransformerBase 在同一目录下，如果不存在需根据实际情况修改
    # 这里为了代码能独立运行，如果原本依赖外部类，请确保环境中有
    class TransformerBase(nn.Module):
        def __init__(self, n_layer, n_head, n, d, k, var, device=None):
            super().__init__()
            self.n_layer = n_layer
            self.n_head = n_head
            self.n = n
            self.d = d
            self.k = k
            self.var = var
            self.device = device

def efficient_linear_attention(P, Q, K, Z, k):
    """
    Optimized efficient linear attention mechanism.
    
    Args:
        P, Q, K: Optimized Parameters vectors [Head, Dim] (formerly matrices)
        Z: Input tensor [Batch, N, Dim]
        k: Number of additional features
    """
    n_curr = Z.shape[1] # Current batch/seq size (z_n)
    d_raw = Z.shape[2] - n_curr - k # d

    # Step 1: decompose Z
    Z_B = Z[:, :, 0:d_raw]       # [B, N, d]
    Z_phi = Z[:, :, d_raw:]      # [B, N, n+k]
    
    # Step 2: extract components from Parameters
    # 原逻辑：Q[:, 0, 0] -> 现在直接是 Q[:, 0]
    # 原逻辑：Q[:, 1:, 0] -> 现在直接是 Q[:, 1:]
    
    Q_B = Q[:, 0]   # [Head]
    K_B = K[:, 0]   # [Head]
    P_B = P[:, 0]   # [Head]
    
    Q_phi = Q[:, 1:] # [Head, n+k]
    K_phi = K[:, 1:] # [Head, n+k]
    P_phi = P[:, 1:] # [Head, n+k]
    
    # Step 3: compute self similarity matrix
    # Attn_B: [Head, Batch, N, N]
    Attn_B = (Q_B * K_B)[:, None, None, None] * torch.einsum('BNi, BMi -> BNM', (Z_B, Z_B))[None, :, :, :]
    
    # QK_phi: [Head, n+k] (Element-wise multiplication)
    QK_phi = Q_phi * K_phi 

    # Attn_phi: [Head, Batch, N, N]
    # Einsum logic preserved: Z_phi(BNi) * QK_phi(Hi) * Z_phi(BMi)
    Attn_phi = torch.einsum('BNi, Hi, BMi -> HBNM', (Z_phi, QK_phi, Z_phi))
    
    Attn = Attn_B + Attn_phi
    
    # Step 4: Compute PZ
    # PZ_B: [Head, Batch, N, d]
    PZ_B = P_B[:, None, None, None] * Z_B[None, :, :, :]
    
    # PZ_phi: [Head, Batch, N, n+k]
    PZ_phi = torch.einsum('Hi, BNi -> HBNi', (P_phi, Z_phi))
    
    PZ = torch.cat((PZ_B, PZ_phi), dim=3)
    
    # Output: [Batch, N, Total_Dim]
    Output = torch.einsum('HBNi, HBNM -> BMi', (PZ, Attn))
    
    return Output / n_curr

class Transformer_E(TransformerBase):
    """
    Optimized Transformer model with efficient parameter usage.
    """
    def __init__(self, n_layer, n_head, n, d, k, var, device=None):
        super().__init__(n_layer, n_head, n, d, k, var, device)
        
        self.total_dim = 1 + n + k
        
        # 1. P, Q, K 参数优化
        # 原本是 [n_layer, n_head, 4, total_dim, total_dim]
        # 但 efficient_linear_attention 只用了第0列。
        # 所以我们将 P, Q, K 压缩为向量 [n_layer, n_head, total_dim]
        self.params_P = nn.Parameter(torch.zeros(n_layer, n_head, self.total_dim))
        self.params_Q = nn.Parameter(torch.zeros(n_layer, n_head, self.total_dim))
        self.params_K = nn.Parameter(torch.zeros(n_layer, n_head, self.total_dim))
        
        # 2. S 参数优化 (对应原 allparam[:, 0, 3, :, :])
        # 原逻辑中 S 只用了 Head 0。
        # 用到的部分：
        #   Sij[0, 0] -> S_B (Scalar)
        #   Sij[1, 1] -> S_phi_n (Scalar)
        #   Sij[-k:, -k:] -> S_phi_k (Matrix k*k)
        self.params_S_scalars = nn.Parameter(torch.zeros(n_layer, 2)) # [:, 0] is B, [:, 1] is phi_n
        self.params_S_k = nn.Parameter(torch.zeros(n_layer, k, k))
        
        # 3. Mask
        param_mask = torch.eye(n, n + k)
        self.register_buffer('init_mask', param_mask) # 使用 buffer 而不是 Parameter(requires_grad=False)
        
        self._init_parameters(var)

    def _init_parameters(self, var):
        with torch.no_grad():
            # P and S (scalars/k-block) 初始化为 0 (基于原代码 logic)
            self.params_P.normal_(0, var)
            self.params_S_scalars.zero_()
            self.params_S_k.zero_()
            
            # Q, K 原本初始化为 Identity 矩阵。
            # 因为现在只有第0列，Identity 的第0列就是 [1, 0, 0, ...]
            # 所以我们将第一个元素设为1 (或基于 normal 叠加)，其余保持初始状态
            self.params_Q.normal_(0, var)
            self.params_K.normal_(0, var)
            
            # 原代码逻辑：
            # allparam[:, :, 1, :, :] = Eye (Q) -> Q column 0 is [1, 0...]
            # allparam[:, :, 2, :, :] = Eye (K) -> K column 0 is [1, 0...]
            # 但是原代码先做了 normal_(0, var) 然后 copy_(eye)。
            # 我们这里直接模拟最终结果：
            
            # 重置 Q, K 为纯 One-hot 风格还是叠加噪声？
            # 原代码: allparam.normal -> index 1 copy eye.
            # 这意味着 Q 和 K 被强制设为了单位阵（也就是第0列是纯粹的[1,0,0...]），没有噪声。
            self.params_Q.zero_()
            self.params_Q[:, :, 0] = 1.0
            
            self.params_K.zero_()
            self.params_K[:, :, 0] = 1.0
            
            # P 是 normal(0, var) 后被 zero_() 吗？
            # 原代码: allparam[:, :, 0, :, :].zero_()
            self.params_P.zero_()

    def forward(self, Z, early_stop=1000):
        # Z shape: [Batch, N, Total]
        z_b, z_n, z_all = Z.shape
        d = z_all - z_n - self.k
        n = self.n # Max N
        k = self.k
        
        # --- Handle Dynamic Batch Size (Masking) ---
        # 这里的 d 是 raw dimensions 的数量
        n_dim = z_all - z_n - k 
        
        if z_n < self.n:
            current_mask = torch.cat(
                (torch.zeros(z_n, n_dim).to(Z.device), 
                 self.init_mask[:z_n, :z_n], 
                 self.init_mask[:z_n, n:]), 
                dim=1
            )
        else:
            current_mask = torch.cat(
                (torch.zeros(n, n_dim).to(Z.device), 
                 self.init_mask), 
                dim=1
            )
            
        Z = Z + current_mask[None, :, :]

        # --- Prepare Parameters for current batch size ---
        # 我们需要根据 z_n 从参数向量中提取对应的部分
        # 向量结构: [0:1] (B部分), [1:1+n] (Phi_n部分), [1+n:end] (Phi_k部分)
        
        if z_n < self.n:
            # Indices to keep: 0 (B), 1..z_n (relevant Phi_n), 1+n..end (Phi_k)
            indices = torch.cat([
                torch.tensor([0], device=Z.device),
                torch.arange(1, 1 + z_n, device=Z.device),
                torch.arange(1 + n, 1 + n + k, device=Z.device)
            ])
            # Slice the vectors
            P_curr = self.params_P[:, :, indices]
            Q_curr = self.params_Q[:, :, indices]
            K_curr = self.params_K[:, :, indices]
        else:
            P_curr = self.params_P
            Q_curr = self.params_Q
            K_curr = self.params_K

        # --- Main Loop ---
        # 保持原本的双重循环结构 (Recurrent application of layers)
        for _ in range(2):
            for i in range(self.n_layer):
                for _ in range(2):
                    Zi = Z
                    
                    # 1. Attention Mechanism
                    Pij = P_curr[i] # [Head, Dim_curr]
                    Qij = Q_curr[i]
                    Kij = K_curr[i]
                    
                    residues = efficient_linear_attention(Pij, Qij, Kij, Zi, k)
                    
                    # 2. Linear Delta (S parameter)
                    # S_B: scalar, S_phi_n: scalar, S_phi_k: matrix
                    Sij_B = self.params_S_scalars[i, 0]
                    Sij_phi_n = self.params_S_scalars[i, 1]
                    Sij_phi_k = self.params_S_k[i]
                    
                    # Decompose Z for Linear Delta
                    Z_B = Z[:, :, :d]        # [Batch, N, d]
                    Z_phi_n = Z[:, :, d:d+z_n] # [Batch, N, z_n]
                    Z_phi_k = Z[:, :, d+z_n:]  # [Batch, N, k]
                    
                    linear_delta = torch.cat((
                        Sij_B * Z_B, 
                        Sij_phi_n * Z_phi_n, 
                        F.linear(input=Z_phi_k, weight=Sij_phi_k)
                    ), dim=2)
                    
                    Z = Zi + residues + linear_delta
                    
        return Z