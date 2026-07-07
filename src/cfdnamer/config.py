from dataclasses import dataclass


@dataclass
class CfDNAConfig:
    vocab_size: int = 8  # A=0, C=1, G=2, T=3, N=4, PAD=5, MASK=6
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    d_ff: int = 3072
    dropout: float = 0.1
    max_seq_len: int = 512
    max_frag_len: int = 512
    max_chrom_id: int = 25  # 1-22, X(23), Y(24)
    total_steps: int = 90000

