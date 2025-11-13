import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForMaskedLM

def get_device():
    """Get best available device for M1 Mac"""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')

def get_bert_models(model_name="prajjwal1/bert-tiny"):
    """
    Load BERT models optimized for small memory footprint
    Returns: tokenizer, bert_model, bert_mlm
    """
    print(f"Loading {model_name}...")
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    bert = AutoModel.from_pretrained(model_name)
    
    try:
        bert_mlm = AutoModelForMaskedLM.from_pretrained(model_name)
    except Exception:
        bert_mlm = None
        print("Warning: MLM head not available, using embedding matrix for decoding")
    
    # Add padding token if not present
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token if tok.eos_token else '[PAD]'
    
    return tok, bert, bert_mlm
