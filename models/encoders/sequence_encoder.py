import json
from pathlib import Path
from typing import List, Sequence

import torch
from torch import nn

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from data.loader import get_max_sequence_length


class SequenceEncoder(nn.Module):
    def __init__(
        self,
        dataset_name: str,
        d_model: int,
        pad_token: str = "[PAD]",
        unk_token: str = "[UNK]",
        sos_token: str = "[SOS]",
        # 新增参数
        use_transformer: bool = True,
        n_heads: int = 4,
        ff_dim: int = 4 * 64,
        n_layers: int = 2,
        dropout: float = 0.1,
        lambda_decay: float = 0.01,
        device: str | None = None,
    ) -> None:
        super().__init__()
        self.dataset_name = dataset_name
        self.d_model = d_model
        self.use_transformer = use_transformer
        self.use_distance_attn = True

        # 1) 载入词表
        metadata_path = Path("data/datasets") / dataset_name / "processed/metadata.json"
        with metadata_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        word2idx = dict(meta["x_word_dict"])

        self.pad_idx = word2idx[pad_token]
        self.unk_idx = word2idx[unk_token]
        self.sos_idx = word2idx[sos_token]

        self.vocab_size = len(word2idx)
        self.word2idx = word2idx

        # 2) 序列最大长度（包含 SOS，左侧 PAD 到定长）
        #self.max_len = get_max_sequence_length(dataset_name) + 1
        self.max_len = get_max_sequence_length(dataset_name)
        if self.max_len < 1:
            self.max_len = 1

        # 3) 基础嵌入层
        self.act_embed = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=d_model,
            padding_idx=self.pad_idx,
        )
        self.pos_embed = nn.Embedding(
            num_embeddings=self.max_len,
            embedding_dim=d_model,
        )

        # 缓存位置索引（不参与梯度）
        self.register_buffer(
            "position_ids",
            torch.arange(self.max_len).unsqueeze(0)
        )

        # 4) 序列建模层（两种模式：标准 Transformer or 距离衰减注意力）
        if self.use_transformer and not self.use_distance_attn:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=ff_dim,
                dropout=dropout,
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers, enable_nested_tensor=False)
        elif self.use_transformer and self.use_distance_attn:        
            self.encoder = nn.ModuleList([
                DistanceAwareSelfAttention(
                    d_model=d_model,
                    n_heads=n_heads,
                    lambda_decay=lambda_decay,
                    dropout=dropout,
                ) for _ in range(n_layers)
            ])
        else:
            self.encoder = None  # 只做 Embedding，不做序列建模

        if device is not None:
            self.to(device)

    def forward(self, prefixes: Sequence[str]) -> torch.Tensor:
        device = next(self.parameters()).device

        # 1) token 化并对齐（_encode_single 负责左侧 PAD 到 max_len）
        token_ids = [self._encode_single(p) for p in prefixes]
        tokens = torch.tensor(token_ids, dtype=torch.long, device=device)  # (B, L)

        # 2) 构造 mask：只把 PAD 当成无效；UNK / SOS（若存在）都视为有效 token
        B, L = tokens.shape
        padding_mask = tokens.eq(self.pad_idx)   # (B, L) True=PAD
        valid_mask = ~padding_mask               # (B, L) True=非PAD（包括UNK、包括SOS若存在）

        # 3) 相对位置 id（适配“左侧 PAD”）：
        #    PAD -> 0
        #    有效 token 从 1 开始递增，直到 valid_len
        #
        # base: 每个位置的绝对索引 0..L-1
        base = torch.arange(L, device=device).unsqueeze(0).expand(B, L)     # (B, L)

        # valid_len: 每条序列中非PAD token 个数
        valid_len = valid_mask.sum(dim=1, keepdim=True)                     # (B, 1)

        # left_pad: 左侧 PAD 数 = L - valid_len
        left_pad = L - valid_len                                            # (B, 1)

        # positions: 对齐到右侧后，非PAD token 位置变为 1..valid_len，PAD 位置 <=0
        positions = (base - left_pad + 1).clamp(min=0)                      # (B, L)
        positions = positions.masked_fill(padding_mask, 0)                  # PAD 固定为 0

        # 4) 基础嵌入（保证 PAD 不叠加位置编码：因为 PAD 的 positions=0，且 padding_idx 的 token embedding 也会是 0）
        x = self.act_embed(tokens)                                          # (B, L, d)
        pos = self.pos_embed(positions)                                     # (B, L, d)
        h = x + pos                                                         # (B, L, d)

        # 5) 可选：序列建模
        if self.encoder is None:
            return h

        if isinstance(self.encoder, nn.TransformerEncoder):
            h = self.encoder(h, src_key_padding_mask=padding_mask)          # (B, L, d)
        else:
            for layer in self.encoder:
                h = layer(h, padding_mask=padding_mask)

        return h  # (B, L, d_model)



    def _encode_single(self, prefix: str) -> List[int]:
        parts = [] if prefix is None or prefix == "" else prefix.split()
        # 不再添加 SOS，只保留真实事件
        ids = [self.word2idx.get(tok, self.unk_idx) for tok in parts]

        if len(ids) > self.max_len:
            # 保留尾部，更靠近当前预测
            ids = ids[-self.max_len:]

        pad_len = self.max_len - len(ids)
        return [self.pad_idx] * pad_len + ids


class DistanceAwareSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        lambda_decay: float = 0.01,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.lambda_decay = lambda_decay
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, _ = x.shape
        device = x.device

        # 静态距离偏置矩阵 M_decay (L, L)
        idx = torch.arange(L, device=device)
        dist = (idx[None, :] - idx[:, None]).abs().float()
        attn_bias = -self.lambda_decay * dist  # (L, L)

        # 自注意力 + 残差
        attn_out, _ = self.attn(
            x, x, x,
            attn_mask=attn_bias,
            key_padding_mask=padding_mask,
            #key_padding_mask=None,    # 忽略 padding_mask
            need_weights=False,
        )
        x = self.norm1(x + self.dropout(attn_out))

        # 前馈 + 残差
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x


def encode_prefix_with_distance_attention(
    encoder: SequenceEncoder,
    prefixes: Sequence[str],
    attn: DistanceAwareSelfAttention,
    ) -> torch.Tensor:
    h = encoder(prefixes)  # (B, L, d_model)
    tokens = torch.tensor([encoder._encode_single(p) for p in prefixes], device=h.device)
    padding_mask = tokens.eq(encoder.pad_idx)
    return attn(h, padding_mask)