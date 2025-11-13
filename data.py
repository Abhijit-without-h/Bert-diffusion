import torch
from torch.utils.data import Dataset

class TextLineDataset(Dataset):
    def __init__(self, lines, tokenizer, max_len=32):
        self.lines = lines
        self.tokenizer = tokenizer
        self.max_len = max_len
        
    def __len__(self):
        return len(self.lines)
    
    def __getitem__(self, idx):
        text = self.lines[idx].strip()
        # Tokenize with truncation and padding
        encoded = self.tokenizer(
            text,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return encoded['input_ids'].squeeze(0)
