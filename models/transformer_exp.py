import torch
from torch import nn
import torch.nn.functional as F
from .transformer_base import TransformerBase

def efficient_linear_attention_exp(P, Q, K, Z, k):
    """
    Efficient linear attention mechanism with exponential activation.
    
    Args:
        P, Q, K: Transformation parameters
        Z: Input tensor
        k: Number of additional features
        
    Returns:
        Output tensor after attention
    """
    n = Z.shape[1]
    d = Z.shape[2] - n - k

    # Step 1: decompose Z
    Z_B = Z[:, :, 0:d]
    Z_phi = Z[:, :, d:]
    
    # Step 2: extract Q_B and Q_phi (and P, K too)
    Q_B = Q[:, 0, 0]
    K_B = K[:, 0, 0]
    P_B = P[:, 0, 0]
    
    Q_phi = Q[:, 1:, 0]
    K_phi = K[:, 1:, 0]
    P_phi = P[:, 1:, 0]
    
    # Step 3: compute self similarity matrix
    Attn_B = (Q_B * K_B)[:, None, None, None] * torch.einsum('BNi, BMi -> BNM', (Z_B, Z_B))[None, :, :, :]
    QK_phi = torch.einsum('Hi, Hi->Hi', (Q_phi, K_phi))
    Attn_phi = torch.einsum('BNi, Hi, BMi -> HBNM', (Z_phi, QK_phi, Z_phi))
    Attn = Attn_B + Attn_phi
    
    # Exponential activation
    Attn = torch.exp(Attn)
    
    # Step 4: Compute PZ
    PZ_B = P_B[:, None, None, None] * Z_B[None, :, :, :]
    PZ_phi = torch.einsum('Hi, BNi -> HBNi', (P_phi, Z_phi))
    PZ = torch.cat((PZ_B, PZ_phi), dim=3)
    
    Output = torch.einsum('HBNi, HBNM -> BMi', (PZ, Attn))
    return Output / n


class Transformer_Exp(TransformerBase):
    """
    Transformer model with exponential activation in the attention mechanism.
    """
    def __init__(self, n_layer, n_head, n, d, k, var, device=None):
        super().__init__(n_layer, n_head, n, d, k, var, device)
        
        # Register model parameters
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
            
        init_mask = torch.cat((torch.zeros(n, d).to(self.device), self.init_mask), dim=1)
        Z = Z + init_mask[None, :, :]

        P = self.allparam[:, :, 0, :, :]
        Q = self.allparam[:, :, 1, :, :]
        K = self.allparam[:, :, 2, :, :]
        S = self.allparam[:, 0, 3, :, :]

        for _ in range(2):
            for i in range(self.n_layer):
                for _ in range(2):
                    Zi = Z
                    residues = 0
                    # The forward map of each layer is given by F(Z) = Z + attention(Z)
                    Pij = P[i, :, :, :]
                    Qij = Q[i, :, :, :]
                    Kij = K[i, :, :, :]
                    Sij = S[i, :, :]
                    
                    residues = residues + efficient_linear_attention_exp(Pij, Qij, Kij, Zi, k)
                    
                    Sij_B = Sij[0, 0]
                    Sij_phi = Sij[1:, 1:]
                    Z_B = Z[:, :, 0:d]
                    Z_phi = Z[:, :, d:]
                    linear_delta = torch.cat((Sij_B * Z_B, torch.nn.functional.linear(input=Z_phi, weight=Sij_phi)), dim=2)
                    
                    Z = Zi + residues + linear_delta
                    
                    # Normalization
                    norms = torch.cat(((Z[:, :, 0:d].norm(p=2, dim=[1, 2]))[:, None, None].expand(Z.shape[0], n, d),
                                      (Z[:, :, d:]+1e-6).norm(p=2, dim=[1])[:, None, :].expand(Z.shape[0], n, n+k)), dim=2)
                    Z = Z / (norms[:, :, :])
                    
                    # Normalize the eigenvector components to have unit norm
                    normalized_eigenvectors = Z[:, :, -self.k:].div(
                        Z[:, :, -self.k:].norm(p=2, dim=2, keepdim=True) + 1e-6
                    )

                    # Concatenate the normalized eigenvectors with the rest of Z
                    Z = torch.cat([Z[:, :, :-self.k], normalized_eigenvectors], dim=2)

        return Z