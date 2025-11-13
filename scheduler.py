import torch
import numpy as np

class SimpleDDPMScheduler:
    def __init__(self, timesteps=200, beta_start=0.0001, beta_end=0.02, device='cpu'):
        self.timesteps = timesteps
        self.device = device
        
        # Linear schedule
        self.betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        self.alphas = 1 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - self.alphas_cumprod)
        
    def q_sample(self, x_0, t):
        """Forward diffusion: add noise to x_0"""
        noise = torch.randn_like(x_0)
        sqrt_alpha_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_one_minus_alpha_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        x_t = sqrt_alpha_t * x_0 + sqrt_one_minus_alpha_t * noise
        return x_t, noise
    
    def p_sample(self, model, x_t, t, attention_mask=None):
        """Reverse diffusion: denoise x_t"""
        with torch.no_grad():
            # Predict noise
            noise_pred = model(x_t, t, attention_mask)
            
            # Get coefficients
            alpha_t = self.alphas[t].view(-1, 1, 1)
            alpha_cumprod_t = self.alphas_cumprod[t].view(-1, 1, 1)
            beta_t = self.betas[t].view(-1, 1, 1)
            sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
            
            # Compute mean
            mean = (1 / torch.sqrt(alpha_t)) * (
                x_t - beta_t / sqrt_one_minus_alpha_cumprod_t * noise_pred
            )
            
            # Add noise (except at t=0)
            if t[0] > 0:
                noise = torch.randn_like(x_t)
                std = torch.sqrt(beta_t)
                x_t_minus_1 = mean + std * noise
            else:
                x_t_minus_1 = mean
                
        return x_t_minus_1
