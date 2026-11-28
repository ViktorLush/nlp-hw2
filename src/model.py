"""Fine-tuned encoder, H5 MMoE and the global LogSigma objective."""
import torch
from torch import nn
from src.encoder import load_encoder, pool_hidden
from src.heads import LanguageMoEHead
from src.losses import GlobalLogSigma


class MMoERC(nn.Module):
    def __init__(self, encoder, cls_id):
        super().__init__()
        self.encoder = encoder
        self.cls_id = cls_id
        self.head = LanguageMoEHead(2 * encoder.config.hidden_size + 32, 10, 6)
        self.logsigma = GlobalLogSigma()
        self.encoder_trainable = False

    def set_stage(self, stage):
        self.encoder_trainable = stage == 'B'
        self.requires_grad_(True)
        self.encoder.requires_grad_(self.encoder_trainable)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if not self.encoder_trainable:
            self.encoder.eval()
        return self

    def forward(self, batch):
        with torch.set_grad_enabled(self.encoder_trainable and torch.is_grad_enabled()):
            hidden = self.encoder(input_ids=batch['input_ids'], attention_mask=batch['attention_mask']).last_hidden_state
            contextual = pool_hidden(hidden, batch, self.cls_id)
        output = self.head(contextual, batch['dataset_id'], batch['language_id'], return_aux=True)
        return {'raw': output.predictions, 'gates_v': output.aux['gates_v'],
                'gates_a': output.aux['gates_a'], 'contextual': contextual}


def initialize_model(config):
    tokenizer, encoder, provenance = load_encoder(config)
    return tokenizer, MMoERC(encoder, tokenizer.cls_token_id), provenance
