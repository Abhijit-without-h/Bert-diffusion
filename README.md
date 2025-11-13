# BERT Diffusion - Conditional Text Generation

Generate text continuations from prompts using diffusion in BERT embedding space, optimized for MacBook M1.

## Features
- **Conditional generation**: Continue text from any prompt
- **Classifier-free guidance**: Better prompt adherence
- **Interactive mode**: Real-time text generation
- **M1 optimized**: Runs efficiently on Apple Silicon

## Installation

```bash
# Clone or extract this repository
cd bert-diffusion

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

## Quick Start

### 1. Generate Training Data
```bash
python generate_data.py
```

### 2. Train the Model
```bash
python train.py
```
Training includes both conditional (with random prefixes) and unconditional generation. Takes ~15-20 minutes on M1 Mac.

### 3. Interactive Generation
```bash
python sample.py
```

Then enter prompts like:
- "The future of AI is"
- "Machine learning can"
- "Once upon a time"

## How It Works

1. **Training**: The model learns to denoise BERT embeddings while conditioning on prompt prefixes
2. **Generation**: Given a prompt, the model:
   - Encodes the prompt with BERT
   - Keeps prompt embeddings fixed
   - Denoises random noise for the continuation
   - Decodes final embeddings to text

## Configuration

Edit settings in `train.py`:
```python
max_len = 48          # Maximum sequence length
batch_size = 8        # Batch size (reduce if OOM)
epochs = 15           # Training epochs  
uncond_prob = 0.1     # Unconditional training probability
```

Edit generation settings in `sample.py`:
```python
max_new_tokens = 30   # Tokens to generate after prompt
temperature = 0.9     # Sampling temperature (0.5-1.5)
cfg_scale = 2.0       # Classifier-free guidance strength (1.0-5.0)
```

## Tips for Better Results

1. **Temperature**: Lower (0.5-0.7) for more focused, higher (1.0-1.3) for creative
2. **CFG Scale**: Higher values (3.0-5.0) follow prompts more closely
3. **Training**: More epochs (20-30) improve quality but take longer
4. **Data**: Add domain-specific text to `data.txt` for specialized generation

## Troubleshooting

### MPS Issues on M1
```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

### Out of Memory
- Reduce `batch_size` to 4 or 2
- Reduce `max_len` to 32
- Use CPU instead: change device to 'cpu' in code

### Poor Generation Quality
- Train for more epochs (20+)
- Increase training data variety
- Adjust temperature and cfg_scale

## Examples

```python
# Prompt: "The future of technology"
# Generated: "The future of technology will transform how we communicate and work together globally"

# Prompt: "Machine learning is"  
# Generated: "Machine learning is a powerful tool for solving complex problems in data science"
```
