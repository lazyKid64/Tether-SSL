import torch
from torch import nn
import torch.nn.functional as F
try:
        
    from .transformer_base import TransformerBase
except:
    from transformer_base import TransformerBase
def efficient_linear_attention_rbf(P, Q, K, Z, k):
    """
    Modified efficient_linear_attention using an RBF kernel on both branches.
    
    Assumptions:
      - Z has shape [B, N, d + N + k], where:
            • d = number of raw dimensions (e.g. 3 for 3D points),
            • N = number of nodes,
            • k = number of extra features.
      - P, Q, K have shape [n_head, 1+N+k, 1+N+k] and are arranged so that:
            • Head 0 is for the B branch (raw 3D coordinates),
            • Heads 1: are for the φ branch.
    
    The output is computed in two parts:
      (a) For the B branch: compute an RBF similarity over Z_B (the first d channels)
          and transform Z_B using the scalar parameters from head 0.
      (b) For the φ branch: compute an RBF similarity over Z_φ (the remaining N+k channels)
          using the corresponding heads, and then transform Z_φ.
    
    Finally, a combined tensor PZ (shape: [n_head, B, N, F] with F = d+(N+k)) is
    multiplied (via an einsum) with the attention tensor (shape: [n_head, B, N, N]).
    
    NOTE: Normalization steps are commented out and the final division by N is removed.
    """
    B = Z.shape[0]             # batch size
    N = Z.shape[1]             # number of nodes
    total = Z.shape[2]         # = d + N + k
    d = total - N - k          # number of raw dimensions

    n_head = P.shape[0]        # total number of heads
    H_phi = n_head - 1         # number of heads for the φ branch

    # --- Split Z into two parts ---
    Z_B = Z[:, :, :d]          # [B, N, d]  (raw point coordinates)
    Z_phi = Z[:, :, d:]        # [B, N, N+k] (Laplacian/extra features)

    # --- Extract parameters for each branch ---
    # B branch (head 0):
    P_B0 = P[0, 0, 0]  # scalar from head 0
    Q_B0 = Q[0, 0, 0]  # scalar from head 0
    K_B0 = K[0, 0, 0]  # scalar from head 0

    # φ branch (heads 1:), only if H_phi > 0
    if H_phi > 0:
        P_phi = P[1:, 0, 0]  # shape: [H_phi]
        Q_phi = Q[1:, 0, 0]  # shape: [H_phi]
        K_phi = K[1:, 0, 0]  # shape: [H_phi]
        QK_phi = Q_phi * K_phi  # shape: [H_phi]
    
    # --- Step 3: Compute self-similarity matrices using RBF formulation ---
    ## (a) B branch (raw coordinates)
    SB = torch.einsum("bni,bmi->bnm", Z_B, Z_B)  # [B, N, N]
    diagB = SB.diagonal(dim1=-2, dim2=-1)         # [B, N]
    SB_sym = SB + SB.transpose(-2, -1) - diagB.unsqueeze(-1) - diagB.unsqueeze(-2)
    factor_B = Q_B0 * K_B0
    SB_sym = factor_B * SB_sym
    Attn_B = SB_sym.unsqueeze(0)                  # [1, B, N, N]
    Attn_B = torch.exp(Attn_B)                    # [1, B, N, N]


    ## (b) φ branch
    if H_phi > 0:
        # Compute raw similarity for Z_φ for each head in φ branch.
        Attn_phi_raw = torch.einsum("bni,h,bmi->hbnm", Z_phi, QK_phi, Z_phi)  # [H_phi, B, N, N]
        diag_phi = Attn_phi_raw.diagonal(dim1=-2, dim2=-1)                     # [H_phi, B, N]
        Attn_phi_sym = Attn_phi_raw + Attn_phi_raw.transpose(-2, -1) \
                      - diag_phi.unsqueeze(-1) - diag_phi.unsqueeze(-2)       # [H_phi, B, N, N]
        Attn_phi = torch.exp(Attn_phi_sym)                                     # [H_phi, B, N, N]
        Attn = torch.cat([Attn_B, Attn_phi * 1 + Attn_B * 1], dim=0)  # [n_head, B, N, N]
    else:
        Attn = Attn_B
    # print('Attn_phi',torch.sum(Attn_phi))
    # print('Attn_B',torch.sum(Attn_B))
    # print(Attn_B[0][0][0])
    # print(Attn_B[0][0][99])
    # --- Step 4: Build the transformed representation tensor PZ ---
    F = d + N + k  # Final feature dimension
    PZ = torch.zeros(n_head, B, N, F, device=Z.device, dtype=Z.dtype)
    # For head 0 (B branch):
    PZ[0, :, :, :d] = P_B0 * Z_B  # [B, N, d]
    if H_phi > 0:
        PZ_phi = torch.einsum("h,bni->hbni", P_phi, Z_phi)  # [H_phi, B, N, (N+k)]
        PZ[1:, :, :, d:] = PZ_phi

    # --- Step 5: Combine with the attention matrix via einsum ---
    Output = torch.einsum("hbni,hbnm->bmi", PZ, Attn)  # [B, N, F]
    # Note: The division by N is removed here.
    return Output


class Transformer_RBF(TransformerBase):
    """
    Transformer model using RBF attention mechanism.
    """
    def __init__(self, n_layer, n_head, n, d, k, var, device=None):
        super().__init__(n_layer, n_head, n, d, k, var, device)
        
        # Parameter tensor shape: [n_layer, n_head, 4, 1+n+k, 1+n+k]
        self.register_parameter('allparam', nn.Parameter(torch.zeros(n_layer, n_head, 4, 1+n+k, 1+n+k)))
        self.register_parameter('init_mask', nn.Parameter(torch.zeros(n, n+k)))
        
        with torch.no_grad():
            self.allparam.normal_(0, var)
            self.allparam[:, :, 0, :, :].zero_()
            self.allparam[:, :, 1, :, :].copy_(torch.eye(1+n+k).to(self.device).expand_as(self.allparam[:, :, 1, :, :]))
            self.allparam[:, :, 2, :, :].copy_(torch.eye(1+n+k).to(self.device).expand_as(self.allparam[:, :, 2, :, :]))
            self.allparam[:, :, 3, :, :].zero_()
            self.init_mask.normal_(0, var)

    def forward(self, Z, early_stop=1000):
        d = self.d
        n = self.n
        k = self.k

        z_b, z_n, z_all = Z.shape
        total = z_all  # = n_dim + N + k
        n_dim = total - z_n - k  # number of raw dimensions
        
        # Prepare the initialization mask based on batch size
        if z_n < self.n:
            # For smaller batch: use only relevant portions of the mask
            init_mask = torch.cat(
                (torch.zeros(z_n, n_dim).to(self.device),  # Zero padding for raw dimensions
                self.init_mask[:z_n, :z_n],           # Top-left corner of mask
                self.init_mask[:z_n, n:]),            # Right part of mask
                dim=1
            )
        else:
            # Full-sized batch: use the complete mask
            init_mask = torch.cat(
                (torch.zeros(n, n_dim).to(self.device),    # Zero padding for raw dimensions
                self.init_mask),                       # Full mask
                dim=1
            )
    
        # if (init_mask)
        Z = Z + init_mask[None, :, :]

        if (z_n < self.n):
            # When batch size is smaller, we need to extract relevant portions of allparam
            # Extract the first (1+z_n) rows and columns for the beginning section
            prefix = self.allparam[:, :, :, :(1+z_n), :(1+z_n)]
            
            # Extract rows from after n and columns from beginning
            mid_rows = self.allparam[:, :, :, (1+n):, :(1+z_n)]
            
            # Extract rows from beginning and columns from after n
            mid_cols = self.allparam[:, :, :, :(1+z_n), (1+n):]
            
            # Extract bottom-right corner (remaining parameters)
            suffix = self.allparam[:, :, :, (1+n):, (1+n):]
            
            # Combine these blocks to form the adjusted parameter tensor
            top_half = torch.cat([prefix, mid_cols], dim=4)
            bottom_half = torch.cat([mid_rows, suffix], dim=4)
            allparam = torch.cat([top_half, bottom_half], dim=3)
        else:
            # Full-sized batch: use the complete parameter tensor
            allparam = self.allparam

        if (z_n < self.n):
            d = z_n
            n = z_n
            k = self.k
        

        P = allparam[:, :, 0, :, :]
        Q = allparam[:, :, 1, :, :]
        K = allparam[:, :, 2, :, :]
        S = allparam[:, 0, 3, :, :]

        # import pdb
        # pdb.set_trace()
        for _ in range(2):
            for i in range(self.n_layer):
                for _ in range(2):
                    Zi = Z
                    residues = 0
                    # Forward map: F(Z) = Z + attention(Z)
                    Pij = P[i, :, :, :]
                    Qij = Q[i, :, :, :]
                    Kij = K[i, :, :, :]
                    Sij = S[i, :, :]
                        
                    residues = residues + efficient_linear_attention_rbf(Pij, Qij, Kij, Zi, k)
                    
                    Sij_B = Sij[0, 0]
                    Sij_phi = Sij[1:, 1:]
                    Z_B = Z[:, :, :n_dim]
                    Z_phi = Z[:, :, n_dim:]
                    # import pdb
                    # pdb.set_trace()
                    linear_delta = torch.cat((Sij_B * Z_B, torch.nn.functional.linear(input=Z_phi, weight=Sij_phi)), dim=2)
                    
                    Z = Zi + residues + linear_delta
                    import pdb
                    # pdb.set_trace()
                    # We can optionally apply normalization here
                    # The commented out code below is for normalization if needed:
                    """
                    norms = torch.cat((
                        (Z[:, :, :d].norm(p=2, dim=[1,2]))[:, None, None].expand(Z.shape[0], n, d),
                        (Z[:, :, d:]+1e-6).norm(p=2, dim=[1])[:, None, :].expand(Z.shape[0], n, n+k)
                    ), dim=2)
                    Z = Z / (norms[:, :, :])
                    normalized_eigenvectors = Z[:, :, -self.k:].div(
                        Z[:, :, -self.k:].norm(p=2, dim=2, keepdim=True) + 1e-6
                    )
                    Z = torch.cat([Z[:, :, :-self.k], normalized_eigenvectors], dim=2)
                    """

        return Z