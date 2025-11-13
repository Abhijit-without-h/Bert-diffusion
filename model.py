import torch
import torch.nn as nn
import math

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class ConditionalDenoiserTransformer(nn.Module):
    def __init__(self, embed_dim, d_model=256, nhead=4, num_layers=3, max_len=128, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.d_model = d_model
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        
        # Input projection
        self.input_proj = nn.Linear(embed_dim, d_model)
        
        # Learned positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        
        # Conditioning token to mark prompt vs generation
        self.cond_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.gen_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        
        # Transformer layers with cross-attention capability
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, 
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, embed_dim)
        )
        
        # Classifier-free guidance
        self.null_embedding = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        
    def forward(self, x_noisy, t, attention_mask=None, cond_mask=None):
        """
        x_noisy: [B, L, embed_dim] - noisy embeddings  
        t: [B] - timestep indices
        attention_mask: [B, L] - 1 for real tokens, 0 for padding
        cond_mask: [B, L] - 1 for conditioning (prompt) tokens, 0 for generation tokens
        """
        B, L, _ = x_noisy.shape
        
        # Project input
        h = self.input_proj(x_noisy)  # [B, L, d_model]
        
        # Add conditioning markers
        if cond_mask is not None:
            # Add different tokens for condition vs generation positions
            cond_tokens = self.cond_token.expand(B, L, -1)
            gen_tokens = self.gen_token.expand(B, L, -1)
            cond_markers = torch.where(cond_mask.unsqueeze(-1) > 0, cond_tokens, gen_tokens)
            h = h + cond_markers * 0.1  # Scale down to not overwhelm
        
        # Add time embedding (only to generation positions if conditional)
        t_emb = self.time_mlp(t.float())  # [B, d_model]
        if cond_mask is not None:
            # Only add time to generation positions
            time_mask = (1 - cond_mask).unsqueeze(-1)  # [B, L, 1]
            h = h + t_emb.unsqueeze(1) * time_mask
        else:
            h = h + t_emb.unsqueeze(1)
        
        # Add positional encoding
        h = h + self.pos_encoding[:, :L, :]
        
        # Create padding mask for transformer
        if attention_mask is not None:
            src_key_padding_mask = (attention_mask == 0)
        else:
            src_key_padding_mask = None
        
        # Apply transformer
        h = self.transformer(h, src_key_padding_mask=src_key_padding_mask)
        
        # Project to embedding space
        noise_pred = self.output_proj(h)
        
        # Only predict noise for generation positions
        if cond_mask is not None:
            # Zero out predictions for conditioning tokens (they shouldn't change)
            noise_pred = noise_pred * (1 - cond_mask).unsqueeze(-1)
        
        return noise_pred