import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import random

from utils import get_bert_models, get_device
from data import TextLineDataset
from model import ConditionalDenoiserTransformer
from scheduler import SimpleDDPMScheduler

def train():
    # Setup
    device = get_device()
    print(f"Using device: {device}")
    
    # Load BERT
    tok, bert, bert_mlm = get_bert_models("prajjwal1/bert-tiny")
    bert = bert.to(device)
    bert.eval()
    
    # Freeze BERT
    for p in bert.parameters():
        p.requires_grad = False
    
    # Load data
    if not os.path.exists("data.txt"):
        print("data.txt not found! Run generate_data.py first.")
        return
        
    with open("data.txt", "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    print(f"Loaded {len(lines)} lines")
    
    # Dataset settings
    max_len = 48  # Increased for prompt + generation
    batch_size = 8
    dataset = TextLineDataset(lines, tok, max_len=max_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize models
    embed_dim = bert.config.hidden_size
    denoiser = ConditionalDenoiserTransformer(
        embed_dim=embed_dim,
        d_model=256,
        nhead=4,
        num_layers=3,
        max_len=max_len,
        dropout=0.1
    ).to(device)
    
    scheduler = SimpleDDPMScheduler(timesteps=200, device=device)
    
    # Training setup
    optimizer = optim.AdamW(denoiser.parameters(), lr=2e-4, weight_decay=0.01)
    mse_loss = nn.MSELoss(reduction='none')
    
    # Training parameters
    epochs = 15
    uncond_prob = 0.1  # 10% unconditional training for classifier-free guidance
    
    print(f"Training for {epochs} epochs...")
    
    for epoch in range(epochs):
        total_loss = 0
        denoiser.train()
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        
        for batch in pbar:
            batch = batch.to(device)
            B, L = batch.shape
            
            # Create attention mask
            attention_mask = (batch != tok.pad_token_id).float()
            
            # Get BERT embeddings
            with torch.no_grad():
                outputs = bert(batch, attention_mask=attention_mask)
                x_0 = outputs.last_hidden_state  # [B, L, embed_dim]
            
            # Create conditioning mask (random prefix as prompt)
            cond_mask = torch.zeros(B, L, device=device)
            
            for i in range(B):
                if random.random() > uncond_prob:  # Conditional training
                    # Find actual sequence length (excluding padding)
                    seq_len = attention_mask[i].sum().int().item()
                    if seq_len > 4:  # Only if sequence is long enough
                        # Random prefix length (20-60% of sequence)
                        prefix_len = random.randint(seq_len // 5, seq_len * 3 // 5)
                        cond_mask[i, :prefix_len] = 1
                # else: leave all zeros for unconditional training
            
            # Sample timesteps
            t = torch.randint(0, scheduler.timesteps, (B,), device=device)
            
            # Add noise (only to non-conditioning positions)
            x_noisy = x_0.clone()
            for i in range(B):
                if cond_mask[i].sum() > 0:  # Has conditioning
                    # Only add noise to generation positions
                    gen_mask = (1 - cond_mask[i]).bool()
                    if gen_mask.sum() > 0:
                        x_0_gen = x_0[i, gen_mask]  # [n_gen, embed_dim]
                        x_t_gen, noise_gen = scheduler.q_sample(
                            x_0_gen.unsqueeze(0), 
                            t[i:i+1]
                        )
                        x_noisy[i, gen_mask] = x_t_gen.squeeze(0)
                else:
                    # Unconditional: add noise to all positions
                    x_t_full, noise_full = scheduler.q_sample(
                        x_0[i:i+1], 
                        t[i:i+1]
                    )
                    x_noisy[i] = x_t_full.squeeze(0)
            
            # Forward pass
            optimizer.zero_grad()
            noise_pred = denoiser(x_noisy, t, attention_mask, cond_mask)
            
            # Compute target noise
            noise_target = torch.zeros_like(x_0)
            for i in range(B):
                if cond_mask[i].sum() > 0:
                    gen_mask = (1 - cond_mask[i]).bool()
                    if gen_mask.sum() > 0:
                        _, noise_i = scheduler.q_sample(
                            x_0[i, gen_mask].unsqueeze(0),
                            t[i:i+1]
                        )
                        noise_target[i, gen_mask] = noise_i.squeeze(0)
                else:
                    _, noise_i = scheduler.q_sample(x_0[i:i+1], t[i:i+1])
                    noise_target[i] = noise_i.squeeze(0)
            
            # Loss only on generation positions
            gen_mask_all = (1 - cond_mask) * attention_mask  # Both non-cond and non-pad
            loss = mse_loss(noise_pred, noise_target).mean(dim=-1)  # [B, L]
            loss = (loss * gen_mask_all).sum() / gen_mask_all.sum().clamp_min(1.0)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(denoiser.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())
        
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")
        
        # Save checkpoint
        torch.save({
            'epoch': epoch,
            'model_state_dict': denoiser.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
        }, f"checkpoint_epoch_{epoch+1}.pt")
        
    print("Training complete!")
    torch.save(denoiser.state_dict(), "denoiser_final.pt")

if __name__ == "__main__":
    train()