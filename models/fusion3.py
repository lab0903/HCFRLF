import json
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, Tuple

from models.encoders.sequence_encoder import SequenceEncoder, encode_prefix_with_distance_attention
from models.encoders.relation_encoder import RelationEncoder
from models.encoders.model_encoder import StateAwareBipartiteGNN


class NextStepPredictor(nn.Module):
    def __init__(
        self,
        dataset_name: str,
        part_name: str,
        num_classes: int,
        d_model: int,
        hidden_mlp: int = 2 * 128,
        rho: float = 0.3,
        lambda_rel: float = 0.5,
        lambda_model: float = 1.0,
        lambda_c: float = 1.0,
        lambda_reg: float = 1.0,
        lambda_base: float = 0.1,
        gamma: float = 1.0,
        eps: float = 1e-6,
        tau: float = 0.5,
        use_distance_attn: bool = False,
        n_heads: int = 4,
        ff_dim: int = 256,
        n_layers: int = 2,
        dropout: float = 0.1,
        num_layers_gnn: int = 2,
        num_workers_marking: int | None = None,
    ) -> None:
        super().__init__()
        self.dataset_name = dataset_name
        self.part_name = part_name
        self.d_model = d_model
        self.num_classes = num_classes

        self.rho = rho
        self.lambda_rel = lambda_rel
        self.lambda_model = lambda_model
        self.lambda_c = lambda_c
        self.lambda_reg = lambda_reg
        self.lambda_base = lambda_base
        self.gamma = gamma
        self.eps = eps
        self.tau = tau

        # 与主模型保持一致：是否使用 Petri 网编码器
        self.use_model_encoder = True

        # 用于测试阶段 permute-rel / zero-rel 实验的 flag（与 PPMMVModel 对齐）
        self.permute_rel = False
        self.zero_rel = False

        # ---------- 编码器 ----------
        # 序列编码器：输出 (B, L, d_model)
        self.seq_encoder = SequenceEncoder(
            dataset_name=dataset_name,
            d_model=d_model,
            use_transformer=True,
            n_heads=n_heads,
            ff_dim=ff_dim,
            n_layers=n_layers,
            dropout=dropout,
        )
        self.use_distance_attn = use_distance_attn
        if use_distance_attn:
            from models.encoders.sequence_encoder import DistanceAwareSelfAttention
            self.dist_attn = DistanceAwareSelfAttention(
                d_model=d_model,
                n_heads=n_heads,
                lambda_decay=1.0,
                dropout=dropout,
            )
        else:
            self.dist_attn = None

        # 关系编码器：共享 seq_encoder 的嵌入和词表
        self.rel_encoder = RelationEncoder(
            sequence_encoder=self.seq_encoder,
            dataset_name=dataset_name,
            part_name=part_name,
            d_model=d_model,
            num_layers=2,
        )

        # 过程模型编码器
        self.model_encoder = StateAwareBipartiteGNN(
            dataset_name=dataset_name,
            part_name=part_name,
            sequence_encoder=self.seq_encoder,
            d_model=d_model,
            num_layers=num_layers_gnn,
            num_workers_marking=num_workers_marking,
        )
        # 确保共享嵌入
        if hasattr(self.model_encoder, "seq_encoder"):
            self.model_encoder.seq_encoder.act_embed = self.seq_encoder.act_embed
            self.model_encoder.act_embed = self.seq_encoder.act_embed

        # ---------- 类别空间映射：y_word_dict -> x_word_dict ----------
        meta_path = Path("data/datasets") / dataset_name / "processed" / "metadata.json"
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        y_word_dict: Dict[str, int] = meta["y_word_dict"]
        x_word_dict: Dict[str, int] = meta["x_word_dict"]

        # 构造 y_idx -> x_idx 的映射向量（长度 = num_classes）
        y_to_x = torch.full((num_classes,), fill_value=self.seq_encoder.unk_idx, dtype=torch.long)
        for act, y_idx in y_word_dict.items():
            y_idx = int(y_idx)
            if y_idx < 0 or y_idx >= num_classes:
                continue
            x_idx = x_word_dict.get(act, self.seq_encoder.unk_idx)
            y_to_x[y_idx] = int(x_idx)
        self.register_buffer("y_to_x", y_to_x)  # (C,)

        # ---------- 视图头和融合参数 ----------
        # 序列视图 logits: c_seq -> (B, C)
        self.seq_head = nn.Linear(d_model, num_classes)

        # 关系视图：concat(c_expanded, h_rel) -> logits_rel (B, C)
        self.rel_mlp = nn.Sequential(
            nn.Linear(2 * d_model, hidden_mlp),
            nn.ReLU(),
            nn.Linear(hidden_mlp, 1),
        )

        # 模型视图：concat(c_expanded, h_model) -> mask logits (B, C)
        self.mask_mlp = nn.Sequential(
            nn.Linear(2 * d_model, hidden_mlp),
            nn.ReLU(),
            nn.Linear(hidden_mlp, 1),
        )

        # ---------- 分层控制流融合模块（公式27-31）----------
        # 门控注意力参数（公式27-28）
        self.W_c = nn.Linear(d_model, d_model)     # 上下文变换
        self.w_rel = nn.Linear(d_model, 1)         # rel视图注意力权重
        self.w_model = nn.Linear(d_model, 1)       # model视图注意力权重
        
        # 投影矩阵（公式29）
        self.W_r = nn.Linear(d_model, d_model)     # rel特征投影
        self.W_m = nn.Linear(d_model, d_model)     # model特征投影
        
        # 门控融合层（公式30-31）
        self.gate_net = nn.Linear(2 * d_model, d_model)  # 计算门控值λ_gate
        self.layer_norm = nn.LayerNorm(d_model)          # 层归一化
        
        # 融合输出头（公式32）
        self.fusion_head = nn.Linear(d_model, num_classes)  # W_out h_fused
        
        # 融合系数 α, β（依赖 c_seq，公式34-35）
        self.alpha_head = nn.Linear(d_model, 1)
        self.beta_head = nn.Linear(d_model, 1)

    # ---------- 工具方法 ----------

    def _aggregate_sequence(self, h_seq_full: torch.Tensor) -> torch.Tensor:
        """
        简单聚合 SequenceEncoder 输出 (B, L, d) -> (B, d)
        这里使用最后一个非 PAD 位置；如果全 PAD 就退化成均值。
        """
        B, L, D = h_seq_full.shape
        device = h_seq_full.device

        # 通过重新编码一次拿到 mask（只用于聚合，不参与梯度）
        # 这里借用 position_ids 长度和 pad_idx 信息
        # 注意：为了避免计算图污染，这里不反向传播
        with torch.no_grad():
            # 重新构造 tokens 以生成 padding_mask
            # 利用 SequenceEncoder 的内部编码函数
            # （这里简单地认为 _encode_single 行为与 forward 一致）
            # 为了避免大量 Python 循环，这里退而求其次，用“最后时间步”近似
            # 如果你希望更精确，可额外暴露 mask。
            last_vec = h_seq_full[:, -1, :]  # (B, d)
            mean_vec = h_seq_full.mean(dim=1)
        # 混合一个简单策略：若最后一步全 0（近似 PAD），则用均值
        use_mean = (last_vec.abs().sum(dim=-1) < 1e-6).float().view(B, 1)
        h_seq = (1 - use_mean) * last_vec + use_mean * mean_vec
        return h_seq

    def _build_active_events_list(
        self,
        prefixes: List[str],
        device: torch.device,
    ) -> List[torch.LongTensor]:
        """
        将前缀序列转为 RelationEncoder 需要的 active_events_list: List[(B,)]
        逻辑参考 rel_predictor.PPMRelOnlyModel。
        """
        word2idx = self.seq_encoder.word2idx
        unk_idx = self.seq_encoder.unk_idx
        B = len(prefixes)

        batch_active_events: List[List[int]] = []
        for prefix in prefixes:
            events = prefix.strip().split() if prefix.strip() else []
            event_indices = [word2idx.get(evt, unk_idx) for evt in events if evt.strip()]
            batch_active_events.append(event_indices)

        max_prefix_len = max((len(evts) for evts in batch_active_events), default=0)
        active_events_list: List[torch.LongTensor] = []
        for pos in range(max_prefix_len):
            pos_events = torch.full((B,), -1, dtype=torch.long, device=device)
            for b, events in enumerate(batch_active_events):
                if pos < len(events):
                    pos_events[b] = events[pos]
            active_events_list.append(pos_events)
        return active_events_list

    def _expand_context(self, c: torch.Tensor) -> torch.Tensor:
        """
        c: (B, d) -> (B, C, d)
        """
        B, D = c.shape
        return c.unsqueeze(1).expand(B, self.num_classes, D)

    # ---------- 前向 ----------

    def forward(
        self,
        prefixes: List[str],
        active_events: torch.LongTensor | None = None,
        graph_state: Dict[str, torch.Tensor] | None = None,
        labels: torch.LongTensor | None = None,
    ) -> Dict[str, Any]:
        device = next(self.parameters()).device
        B = len(prefixes)

        # 1) 序列编码
        if self.use_distance_attn and self.dist_attn is not None:
            h_seq_full = encode_prefix_with_distance_attention(self.seq_encoder, prefixes, self.dist_attn)
        else:
            h_seq_full = self.seq_encoder(prefixes)  # (B, L, d)
        c = self._aggregate_sequence(h_seq_full)  # (B, d)

        # 2) 关系视图编码：先构造 active_events_list，再过 RelationEncoder
        active_events_list = self._build_active_events_list(prefixes, device)
        if len(active_events_list) == 0:
            # 空前缀退化：用全 PAD 的 one-hot，RelationEncoder 会给出全同向量
            print("Warning: active_events_list is None!")
            dummy = torch.full((B,), -1, dtype=torch.long, device=device)
            active_events_list = [dummy]
        H_rel_all = self.rel_encoder(active_events_list)  # (B, N_x, d)

        # 按 y_to_x 抽取类别节点表示 -> h_rel (B, C, d)
        h_rel = H_rel_all[:, self.y_to_x, :]  # (B, C, d)

        # Permutation / Zero-out 实验（与 PPMMVModel 一致）
        if getattr(self, "permute_rel", False):
            perm = torch.randperm(B, device=device)
            h_rel = h_rel[perm]
        if getattr(self, "zero_rel", False):
            h_rel = torch.zeros_like(h_rel)

        # 3) 过程模型视图：z_model (B, d) -> h_model (B, C, d)
        z_model, aux_model = self.model_encoder(prefixes, graph_state=graph_state)
        h_model = z_model.unsqueeze(1).expand(B, self.num_classes, self.d_model)

        # 4) 构造 concat(c_expanded, h_rel / h_model)
        c_expanded = self._expand_context(c)  # (B, C, d)
        rel_feat = torch.cat([c_expanded, h_rel], dim=-1)     # (B, C, 2d)
        model_feat = torch.cat([c_expanded, h_model], dim=-1) # (B, C, 2d)

        # 5) 视图 logits 与 mask
        logits_seq = self.seq_head(c)  # (B, C)
        logits_rel = self.rel_mlp(rel_feat).squeeze(-1)  # (B, C)
        mask_logits = self.mask_mlp(model_feat).squeeze(-1)  # (B, C)
        mask_model = torch.sigmoid(mask_logits)  # (B, C)

        # ========== 分层控制流融合（4.3节，公式27-35）==========
        # 6a) 聚合关系特征：h_rel (B, C, d) -> z_rel (B, d)
        z_rel = h_rel.mean(dim=1)  # 简单平均聚合
        
        # 6b) 门控注意力（公式27-28）
        z_c_transformed = torch.tanh(self.W_c(c))  # (B, d)
        alpha_rel = F.softplus(self.w_rel(z_c_transformed)) + self.eps    # (B, 1)
        alpha_model = F.softplus(self.w_model(z_c_transformed)) + self.eps  # (B, 1)
        
        # 归一化为注意力权重 β_v（公式28）
        alpha_sum = alpha_rel + alpha_model  # (B, 1)
        beta_rel = alpha_rel / alpha_sum     # (B, 1) ∈ (0, 1)
        beta_model = alpha_model / alpha_sum # (B, 1) ∈ (0, 1)
        
        # 6c) 加权融合（公式29）
        h_c = beta_rel * self.W_r(z_rel) + beta_model * self.W_m(z_model)  # (B, d)
        
        # 6d) 门控融合（公式30-31）
        gate_input = torch.cat([c, h_c], dim=-1)  # (B, 2d)
        lambda_gate = torch.sigmoid(self.gate_net(gate_input))  # (B, d)
        h_fused = self.layer_norm(c + lambda_gate * h_c)  # (B, d) 残差连接+LayerNorm
        
        # 6e) 计算融合logits（公式32）
        logits_base = self.fusion_head(h_fused)  # (B, C)
        
        # 7) 融合系数 α, β（公式34-35）
        alpha = torch.sigmoid(self.alpha_head(c))          # (B, 1) ∈ (0, 1)
        beta = F.softplus(self.beta_head(c))               # (B, 1) ∈ (0, ∞)
        alpha_b = alpha.expand(-1, self.num_classes)       # (B, C)
        beta_b = beta.expand(-1, self.num_classes)         # (B, C)

        # 8) 最终融合（公式33）
        logits_final = (
            logits_seq
            + self.gamma * logits_base
            + alpha_b * logits_rel
            + beta_b * torch.log(mask_model + self.eps)
        )  # (B, C)

        probs = F.softmax(logits_final, dim=-1)

        aux: Dict[str, Any] = {
            "c": c,
            "h_rel": h_rel,
            "h_model": h_model,
            "z_rel": z_rel,
            "h_c": h_c,
            "h_fused": h_fused,
            "logits_seq": logits_seq,
            "logits_rel": logits_rel,
            "logits_base": logits_base,
            "mask_model": mask_model,
            "alpha": alpha,
            "beta": beta,
            "beta_rel": beta_rel,
            "beta_model": beta_model,
            "lambda_gate": lambda_gate,
            **(aux_model if isinstance(aux_model, dict) else {}),
        }

        out: Dict[str, Any] = {
            "logits": logits_final,
            "probs": probs,
            "aux": aux,
        }

        # 8) 损失
        if labels is not None:
            if labels.dim() != 1 or labels.size(0) != B:
                raise ValueError(f"labels must be (B,), got {tuple(labels.shape)}")

            # 主 CE 损失（公式36）
            L_pred = F.cross_entropy(logits_final, labels)

            # 关系视图辅助 CE（公式22）
            L_rel = F.cross_entropy(logits_rel, labels)

            # 允许性损失（公式23）：希望真实类别的 mask_model[y] 越大越好
            batch_idx = torch.arange(B, device=device)
            mask_y = mask_model[batch_idx, labels]  # (B,)
            L_model = -torch.log(mask_y + self.eps).mean()

            # 子集一致性（公式25）：mask_model 不应显著大于 p_rel
            p_rel = torch.sigmoid(logits_rel)
            L_c = F.relu(mask_model - p_rel).mean()

            # 预算约束（公式26）：mask_model 的平均激活比例接近 rho
            mask_mean = mask_model.mean(dim=1)  # (B,)
            L_reg = ((mask_mean - self.rho) ** 2).mean()
            
            # 基础融合损失（公式37中的L_base = corr(ℓ^base, ℓ^seq)²）
            # 计算 logits_base 和 logits_seq 之间的相关性
            logits_base_centered = logits_base - logits_base.mean(dim=1, keepdim=True)
            logits_seq_centered = logits_seq - logits_seq.mean(dim=1, keepdim=True)
            
            # 计算余弦相似度的平方
            correlation = F.cosine_similarity(logits_base_centered, logits_seq_centered, dim=1)  # (B,)
            L_base = (correlation ** 2).mean()  # 希望最小化相关性平方

            # 总损失（公式37）
            loss = (
                L_pred
                + self.lambda_rel * L_rel
                + self.lambda_model * L_model
                + self.lambda_c * L_c
                + self.lambda_reg * L_reg
                + self.lambda_base * L_base
            )

            out["loss"] = loss
            out["loss_ce"] = L_pred
            out["loss_rel_aux"] = L_rel
            out["loss_model"] = L_model
            out["loss_c"] = L_c
            out["loss_reg"] = L_reg
            out["loss_base"] = L_base
            # 其余两个损失放在 aux 里或单独记名
            out["loss_cond_align"] = torch.tensor(0.0, device=device)
            out["loss_norm"] = torch.tensor(0.0, device=device)

        return out