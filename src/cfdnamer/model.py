import torch
import torch.nn as nn

from .config import CfDNAConfig
from .layers import GenomicPosEmbedding, RMSNorm, RotaryEmbedding, TransformerBlock


class AdvancedCfDNAModel(nn.Module):
    def __init__(self, config: CfDNAConfig):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model, padding_idx=5)
        self.frag_len_embedding = nn.Embedding(config.max_frag_len + 1, config.d_model)
        self.meth_pos_embedding = nn.Embedding(2, config.d_model)
        self.chrom_embedding = nn.Embedding(config.max_chrom_id, config.d_model)
        self.genomic_pos_embedding = GenomicPosEmbedding(config.d_model)

        self.emb_dropout = nn.Dropout(config.dropout)
        self.rope = RotaryEmbedding(config.d_model // config.n_heads, 2048)

        self.layers = nn.ModuleList(
            [TransformerBlock(config, self.rope) for _ in range(config.n_layers)]
        )
        self.final_norm = RMSNorm(config.d_model)

        self.lm_head = nn.Linear(config.d_model, config.vocab_size)
        self.methylation_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_model),
            nn.LayerNorm(config.d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(config.d_model, 1),
        )
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, meth_ind, frag_len, chrom_id, start_pos, attention_mask=None):
        _, seq_len = input_ids.shape
        x = self.token_embedding(input_ids)

        x_frag = self.frag_len_embedding(
            torch.clamp(frag_len, 0, self.config.max_frag_len)
        ).unsqueeze(1)
        x_meth = self.meth_pos_embedding(meth_ind)
        x_chrom = self.chrom_embedding(
            torch.clamp(chrom_id, 0, self.config.max_chrom_id - 1)
        ).unsqueeze(1)
        x_gpos = self.genomic_pos_embedding(start_pos, seq_len)

        x = x + x_frag + x_meth + x_chrom + x_gpos
        x = self.emb_dropout(x)

        for layer in self.layers:
            x = layer(x, mask=attention_mask)

        hidden = self.final_norm(x)
        meth_logits = self.methylation_head(hidden)
        lm_logits = self.lm_head(hidden)
        return meth_logits, lm_logits

