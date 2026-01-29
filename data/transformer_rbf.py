import torch
from torch import nn
import torch.nn.functional as F

try:
    from .transformer_base import TransformerBase
except:
    # 简单的 Base 类占位，确保代码可运行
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

def efficient_linear_attention_rbf(P, Q, K, Z, k):
    """
    Optimized RBF attention mechanism.
    
    Args:
        P, Q, K: Optimized Parameter vectors [n_head] (Scalars per head)
        Z: Input tensor [B, N, Total_Dim]
        k: Number of extra features
    """
    B = Z.shape[0]
    N = Z.shape[1]
    total = Z.shape[2]
    d = total - N - k  # raw dimensions

    n_head = P.shape[0]
    H_phi = n_head - 1

    # --- Step 1: Split Z ---
    Z_B = Z[:, :, :d]        # [B, N, d]
    Z_phi = Z[:, :, d:]      # [B, N, N+k]

    # --- Step 2: Extract Parameters (Scalars) ---
    # B branch (Head 0)
    P_B0 = P[0]
    Q_B0 = Q[0]
    K_B0 = K[0]

    # Phi branch (Head 1:)
    if H_phi > 0:
        P_phi = P[1:]  # [H_phi]
        Q_phi = Q[1:]
        K_phi = K[1:]
        QK_phi = Q_phi * K_phi

    # --- Step 3: Compute Self-Similarity (RBF) ---
    
    # (a) B branch: Standard RBF on coordinates
    # SB: [B, N, N]
    SB = torch.einsum("bni,bmi->bnm", Z_B, Z_B)
    diagB = SB.diagonal(dim1=-2, dim2=-1) # [B, N]
    
    # Compute squared distance: ||x-y||^2 = x^2 + y^2 - 2xy
    # Note: The logic below follows the original code's symmetry construction
    SB_sym = SB + SB.transpose(-2, -1) - diagB.unsqueeze(-1) - diagB.unsqueeze(-2)
    
    # Apply Learnable Scaling
    Attn_B = torch.exp((Q_B0 * K_B0) * SB_sym).unsqueeze(0) # [1, B, N, N]

    # (b) Phi branch
    if H_phi > 0:
        # Attn_phi_raw: [H_phi, B, N, N]
        # Weighted inner product for phi features
        Attn_phi_raw = torch.einsum("bni,h,bmi->hbnm", Z_phi, QK_phi, Z_phi)
        
        diag_phi = Attn_phi_raw.diagonal(dim1=-2, dim2=-1)
        Attn_phi_sym = Attn_phi_raw + Attn_phi_raw.transpose(-2, -1) \
                       - diag_phi.unsqueeze(-1) - diag_phi.unsqueeze(-2)
        
        Attn_phi = torch.exp(Attn_phi_sym) # [H_phi, B, N, N]
        
        # Combine: Head 0 is B, Heads 1: are Phi + B
        Attn = torch.cat([Attn_B, Attn_phi + Attn_B], dim=0)
    else:
        Attn = Attn_B

    # --- Step 4: Build Transformed Z (PZ) ---
    F_dim = d + N + k
    # Pre-allocate output container
    PZ_all = torch.zeros(n_head, B, N, F_dim, device=Z.device, dtype=Z.dtype)

    # Branch B transformation
    PZ_all[0, :, :, :d] = P_B0 * Z_B

    # Branch Phi transformation
    if H_phi > 0:
        # Einsum: P_phi[h] * Z_phi[b,n,i] -> [h, b, n, i]
        PZ_phi = torch.einsum("h,bni->hbni", P_phi, Z_phi)
        PZ_all[1:, :, :, d:] = PZ_phi

    # --- Step 5: Final Combination ---
    # Output: [B, N, F_dim]
    Output = torch.einsum("hbni,hbnm->bmi", PZ_all, Attn)

    return Output


class Transformer_RBF(TransformerBase):
    """
    Optimized Transformer model using RBF attention mechanism.
    All unused parameters have been removed to save memory.
    """
    def __init__(self, n_layer, n_head, n, d, k, var, device=None):
        super().__init__(n_layer, n_head, n, d, k, var, device)
        
        # 1. P, Q, K 参数优化
        # 原逻辑中，RBF kernel 只用到了 Parameter 矩阵的 [0,0] 元素
        # 所以我们将矩阵压缩为标量: [n_layer, n_head]
        self.params_P = nn.Parameter(torch.zeros(n_layer, n_head))
        self.params_Q = nn.Parameter(torch.zeros(n_layer, n_head))
        self.params_K = nn.Parameter(torch.zeros(n_layer, n_head))
        
        # 2. S 参数优化
        # S 只使用了 [0,0], [1,1] 和右下角的 k*k 块
        self.params_S_scalars = nn.Parameter(torch.zeros(n_layer, 2)) # [0]: S_B, [1]: S_phi_n
        self.params_S_k = nn.Parameter(torch.zeros(n_layer, k, k))    # S_phi_k
        
        # 3. Mask Buffer
        param_mask = torch.eye(n, n + k)
        # 使用 register_buffer 确保它不作为梯度参数，但随模型保存
        self.register_buffer('init_mask', param_mask)
        
        self._init_parameters(var)

    def _init_parameters(self, var):
        """
        Replicating the exact initialization logic from the original code
        but mapped to the new optimized tensors.
        """
        with torch.no_grad():
            # 1. P initialized to 0 (Original: normal -> zero_)
            self.params_P.zero_()
            
            # 2. Q, K initialized to Identity diagonal (1.0)
            # Original: normal -> copy_(eye). Element [0,0] of eye is 1.
            self.params_Q.fill_(1.0)
            self.params_K.fill_(1.0)
            
            # 3. S initialized to 0
            self.params_S_scalars.zero_()
            self.params_S_k.zero_()
            
            # 4. Mask
            self.init_mask.normal_(0, var)

    def forward(self, Z, early_stop=1000):
        # Z shape: [Batch, N, Total_Dim]
        z_b, z_n, z_all = Z.shape
        d = z_all - z_n - self.k
        n = self.n # Max N
        k = self.k
        
        # --- Handle Dynamic Masking ---
        # 这里的 d 是 raw dimensions
        n_dim = z_all - z_n - k 
        
        if z_n < self.n:
            # 动态切片 mask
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

        # --- Main Loop ---
        # 因为参数现在是标量，不需要像原代码那样根据 z_n 进行复杂的切片拼接
        # 直接传入整层的参数即可
        
        for _ in range(2):
            for i in range(self.n_layer):
                for _ in range(2):
                    Zi = Z
                    
                    # 1. RBF Attention
                    # P, Q, K are vectors of size [n_head]
                    Pij = self.params_P[i]
                    Qij = self.params_Q[i]
                    Kij = self.params_K[i]
                    
                    residues = efficient_linear_attention_rbf(Pij, Qij, Kij, Zi, k)
                    
                    # 2. Linear Delta (S 参数)
                    Sij_B = self.params_S_scalars[i, 0]     # Scalar
                    Sij_phi_n = self.params_S_scalars[i, 1] # Scalar
                    Sij_phi_k = self.params_S_k[i]          # Matrix [k, k]
                    
                    # Decompose Z
                    Z_B = Z[:, :, :d]          # [B, N, d]
                    Z_phi_n = Z[:, :, d:d+z_n] # [B, N, current_N]
                    Z_phi_k = Z[:, :, d+z_n:]  # [B, N, k]
                    
                    linear_delta = torch.cat((
                        Sij_B * Z_B, 
                        Sij_phi_n * Z_phi_n, 
                        F.linear(input=Z_phi_k, weight=Sij_phi_k)
                    ), dim=2)
                    
                    Z = Zi + residues + linear_delta
                    
        return Z