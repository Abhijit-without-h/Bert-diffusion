import torch
import torch.nn.functional as F
from tqdm import tqdm
import os
import time

from utils import get_bert_models, get_device
from model import ConditionalDenoiserTransformer
from scheduler import SimpleDDPMScheduler

class ConditionalSampler:
    def __init__(self, device='cpu'):
        self.device = device
        self.load_models()
        
    def load_models(self):
        """Load all required models"""
        print("Loading models...")
        
        # Load BERT
        self.tok, self.bert, self.bert_mlm = get_bert_models("prajjwal1/bert-tiny")
        self.bert = self.bert.to(self.device)
        self.bert.eval()
        if self.bert_mlm:
            self.bert_mlm = self.bert_mlm.to(self.device)
            self.bert_mlm.eval()
        
        # Load denoiser
        embed_dim = self.bert.config.hidden_size
        self.denoiser = ConditionalDenoiserTransformer(
            embed_dim=embed_dim,
            d_model=256,
            nhead=4,
            num_layers=3,
            max_len=48
        ).to(self.device)
        
        # Find and load checkpoint
        model_path = self.find_model()
        if model_path:
            print(f"Loading weights from {model_path}")
            if 'checkpoint' in model_path:
                checkpoint = torch.load(model_path, map_location=self.device)
                self.denoiser.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.denoiser.load_state_dict(torch.load(model_path, map_location=self.device))
            self.denoiser.eval()
        else:
            raise FileNotFoundError("No trained model found! Run train.py first.")
        
        # Initialize scheduler
        self.scheduler = SimpleDDPMScheduler(timesteps=200, device=self.device)
        
    def find_model(self):
        """Find the best available model checkpoint"""
        if os.path.exists("denoiser_final.pt"):
            return "denoiser_final.pt"
        
        checkpoints = [f for f in os.listdir('.') if f.startswith('checkpoint_epoch_')]
        if checkpoints:
            return sorted(checkpoints)[-1]
        return None
    
    def encode_prompt(self, prompt, max_prompt_len=20):
        """Encode prompt text to embeddings"""
        # Tokenize prompt
        encoded = self.tok(
            prompt,
            max_length=max_prompt_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        # Get BERT embeddings for prompt
        with torch.no_grad():
            outputs = self.bert(input_ids, attention_mask=attention_mask)
            prompt_embeddings = outputs.last_hidden_state  # [1, prompt_len, embed_dim]
        
        # Find actual prompt length (excluding padding)
        actual_len = attention_mask.sum().item()
        
        return prompt_embeddings, attention_mask, actual_len
    
    def generate_conditional(self, prompt, max_new_tokens=30, temperature=1.0, cfg_scale=2.0, animate=False):
        """Generate text conditioned on a prompt"""
        self.denoiser.eval()
        
        # Encode prompt
        prompt_emb, prompt_mask, prompt_len = self.encode_prompt(prompt, max_prompt_len=20)
        
        # Total sequence length
        model_max_len = self.denoiser.pos_encoding.shape[1]
        total_len = prompt_emb.shape[1] + max_new_tokens
        if total_len > model_max_len:
            total_len = model_max_len
            max_new_tokens = total_len - prompt_emb.shape[1]
        
        # Initialize full sequence
        x_t = torch.randn(1, total_len, self.denoiser.embed_dim, device=self.device)
        
        # Replace prompt portion with actual prompt embeddings
        x_t[:, :prompt_emb.shape[1], :] = prompt_emb
        
        # Create masks
        full_attention_mask = torch.ones(1, total_len, device=self.device)
        full_attention_mask[:, :prompt_emb.shape[1]] = prompt_mask
        
        cond_mask = torch.zeros(1, total_len, device=self.device)
        cond_mask[:, :prompt_len] = 1  # Mark actual prompt tokens as conditioning
        
        # Reverse diffusion
        timesteps = range(self.scheduler.timesteps-1, -1, -1)
        if not animate:
            timesteps = tqdm(timesteps, desc="Generating")

        for t in timesteps:
            if animate and (t % 20 == 0 or t == 0):
                os.system('cls' if os.name == 'nt' else 'clear')
                print(f"Timestep: {t}/{self.scheduler.timesteps}")
                # Decode only the generated part for the animation
                decoded_text = self.decode_embeddings(x_t[0], full_attention_mask[0])
                print(f"Output: {decoded_text}")
                time.sleep(0.1)

            t_batch = torch.tensor([t], device=self.device)
            
            with torch.no_grad():
                # Conditional prediction
                noise_pred_cond = self.denoiser(x_t, t_batch, full_attention_mask, cond_mask)
                
                if cfg_scale > 1.0:
                    # Unconditional prediction for classifier-free guidance
                    noise_pred_uncond = self.denoiser(x_t, t_batch, full_attention_mask, 
                                                     torch.zeros_like(cond_mask))
                    # Classifier-free guidance
                    noise_pred = noise_pred_uncond + cfg_scale * (noise_pred_cond - noise_pred_uncond)
                else:
                    noise_pred = noise_pred_cond
                
                # Only update generation positions
                gen_mask = (1 - cond_mask).bool()
                
                # Compute x_{t-1} only for generation positions
                if t > 0:
                    # Get coefficients
                    alpha_t = self.scheduler.alphas[t].view(-1, 1, 1)
                    beta_t = self.scheduler.betas[t].view(-1, 1, 1)
                    sqrt_one_minus_alpha_cumprod_t = self.scheduler.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
                    
                    # Compute mean
                    mean = (1 / torch.sqrt(alpha_t)) * (
                        x_t - beta_t / sqrt_one_minus_alpha_cumprod_t * noise_pred
                    )
                    
                    # Add noise
                    noise = torch.randn_like(x_t) * temperature
                    std = torch.sqrt(beta_t)
                    x_t_new = mean + std * noise
                else:
                    # Last step: no noise
                    alpha_t = self.scheduler.alphas[t].view(-1, 1, 1)
                    beta_t = self.scheduler.betas[t].view(-1, 1, 1)
                    sqrt_one_minus_alpha_cumprod_t = self.scheduler.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
                    x_t_new = (1 / torch.sqrt(alpha_t)) * (
                        x_t - beta_t / sqrt_one_minus_alpha_cumprod_t * noise_pred
                    )
                
                # Update only generation positions
                x_t[:, gen_mask[0]] = x_t_new[:, gen_mask[0]]
        
        # Decode to tokens
        return self.decode_embeddings(x_t[0], full_attention_mask[0])
    
    def generate_unconditional(self, seq_len=32, animate=False):
        """Generate text without conditioning"""
        self.denoiser.eval()
        
        # Start from noise
        x_t = torch.randn(1, seq_len, self.denoiser.embed_dim, device=self.device)
        attention_mask = torch.ones(1, seq_len, device=self.device)
        
        # Reverse diffusion
        timesteps = range(self.scheduler.timesteps-1, -1, -1)
        if not animate:
            timesteps = tqdm(timesteps, desc="Generating")

        for t in timesteps:
            if animate and (t % 20 == 0 or t == 0):
                os.system('cls' if os.name == 'nt' else 'clear')
                print(f"Timestep: {t}/{self.scheduler.timesteps}")
                decoded_text = self.decode_embeddings(x_t[0], attention_mask[0])
                print(f"Output: {decoded_text}")
                time.sleep(0.1)

            t_batch = torch.tensor([t], device=self.device)
            x_t = self.scheduler.p_sample(self.denoiser, x_t, t_batch, attention_mask)
        
        return self.decode_embeddings(x_t[0], attention_mask[0])
    
    def decode_embeddings(self, embeddings, attention_mask):
        """Decode embeddings to text"""
        # Use MLM head if available
        if self.bert_mlm is not None:
            with torch.no_grad():
                lm_head = self.bert_mlm.cls.predictions
                logits = lm_head(embeddings)  # [seq_len, vocab_size]
        else:
            # Fallback: embedding similarity
            emb_matrix = self.bert.embeddings.word_embeddings.weight
            logits = F.linear(embeddings, emb_matrix)
        
        # Decode only non-padding positions
        valid_len = attention_mask.sum().int().item()
        token_ids = torch.argmax(logits[:valid_len], dim=-1).cpu().numpy()
        text = self.tok.decode(token_ids, skip_special_tokens=True)
        return text

def interactive_mode():
    """Interactive prompt-based generation"""
    device = get_device()
    print(f"Using device: {device}")
    
    sampler = ConditionalSampler(device)
    print("\n" + "="*50)
    print("Interactive Text Generation with Diffusion")
    print("="*50)
    print("\nCommands:")
    print("  - Type a prompt and press Enter to generate")
    print("  - Type 'random' for unconditional generation")
    print("  - Type 'quit' to exit")
    print("-"*50)
    
    while True:
        prompt = input("\nEnter prompt (or 'quit'/'random'): ").strip()
        
        if prompt.lower() == 'quit':
            break
        elif prompt.lower() == 'random':
            animation_choice = input("Animate generation? (y/n): ").lower()
            animate = animation_choice == 'y'
            if not animate:
                print("\nGenerating random text...")
            text = sampler.generate_unconditional(seq_len=32, animate=animate)
            if animate:
                os.system('cls' if os.name == 'nt' else 'clear')
                print("Final result:")
            print(f"Generated: {text}")
        elif prompt:
            animation_choice = input("Animate generation? (y/n): ").lower()
            animate = animation_choice == 'y'
            
            if not animate:
                print(f"\nPrompt: {prompt}")
                print("Generating...")

            text = sampler.generate_conditional(
                prompt, 
                max_new_tokens=30,
                temperature=0.9,
                cfg_scale=2.0,
                animate=animate
            )
            if animate:
                os.system('cls' if os.name == 'nt' else 'clear')
                print("Final result:")
            print(f"Generated: {text}")
        else:
            print("Please enter a prompt or command.")

def main():
    interactive_mode()

if __name__ == "__main__":
    main()