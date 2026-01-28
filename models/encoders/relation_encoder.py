import json
from pathlib import Path
import pytest
import tempfile
from typing import List

import torch
from torch import nn
import pandas as pd

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from models.encoders.sequence_encoder import SequenceEncoder


def build_event_relation_adj(
    dataset_name: str,
    part_name: str,
    word2idx: dict[str, int],
    normalize: bool = True,
    ) -> torch.Tensor:
    
    graph_dir = Path("data/datasets") / dataset_name / "event_relation_graph"
    if not graph_dir.is_dir():
        raise FileNotFoundError(f"未找到 event_relation_graph 目录: {graph_dir}")

    num_nodes = len(word2idx)
    A = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)

    # csv_files = sorted(graph_dir.glob("*.csv"))
    csv_files = graph_dir / f"{part_name}.csv"
    if not csv_files:
        raise FileNotFoundError(f"{graph_dir} 中未找到任何 .csv 图文件")

    df = pd.read_csv(csv_files)
    if not {"src", "dst", "Intensity"}.issubset(df.columns):
        raise ValueError(f"{csv_files} 缺少 src/dst/Intensity 列")

    for _, row in df.iterrows():
        src = str(row["src"])
        dst = str(row["dst"])
        w = float(row["Intensity"])
        if src not in word2idx or dst not in word2idx:
        # 元数据中未出现的活动，丢弃
            print("事件关系图中出现未知节点！")
            continue
        i = word2idx[src]
        j = word2idx[dst]
        A[i, j] += w
        

    if normalize:
        row_sum = A.sum(dim=1, keepdim=True)
        # 避免除以 0：对没有出边的节点保留全 0 行
        row_sum[row_sum == 0.0] = 1.0
        A = A / row_sum

    return A  # (N, N)


class EventGCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.W_out = nn.Linear(in_dim, out_dim, bias=False)   # 出边信息
        self.W_in = nn.Linear(in_dim, out_dim, bias=False)    # 入边信息
        self.W_self = nn.Linear(in_dim, out_dim, bias=False)  # 自环 / 自特征
        self.act = nn.ReLU()

    def forward(self, H: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """
        H: (B, N, F_in)
        A: (N, N)
        返回: (B, N, F_out)
        """
        B, N, _ = H.shape
        device = H.device

        # 批量化邻接矩阵 (B, N, N)
        A_batch = A.to(device).unsqueeze(0).expand(B, -1, -1)
        A_T_batch = A_batch.transpose(1, 2)

        # A H^{(l)}、A^T H^{(l)}
        AH = A_batch.bmm(H)       # (B, N, F_in)
        A_T_H = A_T_batch.bmm(H)  # (B, N, F_in)

        out_term = self.W_out(AH)     # (B, N, F_out)
        in_term = self.W_in(A_T_H)    # (B, N, F_out)
        self_term = self.W_self(H)    # (B, N, F_out)

        H_next = out_term + in_term + self_term
        return self.act(H_next)


class RelationEncoder(nn.Module):
    def __init__(
        self,
        sequence_encoder: SequenceEncoder,
        dataset_name: str,
        part_name: str,
        d_model: int | None = None,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.dataset_name = dataset_name

        # 1) 共享事件嵌入矩阵（保证与 SequenceEncoder 一致）
        self.act_embed = sequence_encoder.act_embed  # nn.Embedding
        self.word2idx = sequence_encoder.word2idx
        self.vocab_size = sequence_encoder.vocab_size
        # 嵌入维度（必须与 sequence_encoder 一致）
        self.embed_dim = sequence_encoder.d_model

        if d_model is None:
            d_model = sequence_encoder.d_model
        self.d_model = d_model

        # 2) 动态节点特征初始化中的“激活向量” p_act
        #    维度与事件嵌入一致，用于加到被激活节点上
        #self.p_act = nn.Parameter(torch.zeros(d_model))
        self.p_act = nn.Parameter(torch.zeros(self.embed_dim))
        nn.init.xavier_uniform_(self.p_act.view(1, -1))

        # 3) 概率邻接矩阵 A（根据 event_relation_graph 构建）
        A = build_event_relation_adj(dataset_name, part_name, self.word2idx, normalize=True)
        # 存为 buffer，在训练中不会被更新
        self.register_buffer("A", A)

        # 4) 多层关系图卷积
        layers = []
        if num_layers > 0:
            layers.append(EventGCNLayer(self.embed_dim, d_model))
        for _ in range(num_layers - 1):
            layers.append(EventGCNLayer(d_model, d_model))
        self.layers = nn.ModuleList(layers)

    def init_node_features(self, active_events_list: List[torch.LongTensor]) -> torch.Tensor:
        """
        实现"动态节点特征初始化"：
        
            h_i^{(0)} = e_{a_i} + I(i in {a(e_1), ..., a(e_k)}) * p_act
        
        - e_{a_i}: 来自共享的事件嵌入矩阵 act_embed.weight
        - I(·): 当前图中被激活事件的位置（multi-hot）
        - p_act: 可学习激活向量 (d_model,)
        
        输入:
        - active_events_list: List[torch.LongTensor]，每个元素是 (B,) 的张量，表示一个激活事件
            所有激活事件会被合并，形成 multi-hot 掩码
        """
        device = active_events_list[0].device if len(active_events_list) > 0 else next(self.parameters()).device
        B = active_events_list[0].shape[0] if len(active_events_list) > 0 else 1
        N = self.vocab_size

        # 基础特征：所有事件的嵌入 (N, d_model) -> 复制到每个样本
        E = self.act_embed.weight  # (N, d_model)
        H0 = E.to(device).unsqueeze(0).expand(B, -1, -1).clone()  # (B, N, d_model)

        # 构造 multi-hot 激活掩码：mask[b, i] = 1 表示第 b 个样本中第 i 个事件被激活
        mask = torch.zeros((B, N), dtype=torch.float32, device=device)  # (B, N)
        for active_events in active_events_list:
            # active_events: (B,)
            valid = (active_events >= 0)  # (B,)
            if valid.any():
                safe_ids = active_events.clone()
                safe_ids[~valid] = 0  # 占位，不让 one_hot 报错
                one_hot = torch.nn.functional.one_hot(safe_ids, num_classes=N).float()  # (B, N)
                one_hot = one_hot * valid.float().unsqueeze(-1)  # 把无效位置清零
                mask = mask + one_hot
        
        # 归一化：如果某个节点被多个事件激活，保持为1（使用 clamp）
        mask = mask.clamp(0, 1)
        mask = mask.unsqueeze(-1)  # (B, N, 1)

        # 将 p_act 加到被激活的节点上
        H0 = H0 + mask * self.p_act.to(device).view(1, 1, -1)  # 广播加

        return H0  # (B, N, d_model)

    def forward(self, active_events_list: List[torch.LongTensor]) -> torch.Tensor:
        """
        输入：
        - active_events_list: List[torch.LongTensor]
            每个元素是 (B,) 的张量，表示前缀中的一个激活事件索引
            所有事件都会被标记为激活节点

        输出：
        - H: (B, N, d_model)
            经过多层关系图卷积后的节点表示。
        """
        device = active_events_list[0].device if len(active_events_list) > 0 else next(self.parameters()).device
        A = self.A.to(device)

        # 动态节点特征初始化
        H = self.init_node_features(active_events_list)  # (B, N, d_model)

        # 图卷积传播
        for layer in self.layers:
            H = layer(H, A)  # (B, N, d_model)

        return H               


if __name__ == "__main__":
    # 1) 创建 SequenceEncoder（与你的 prefix 编码保持一致）
    seq = SequenceEncoder(dataset_name="helpdesk", d_model=128).to("cpu")

    # 2) 创建 RelationEncoder，传入共享的 seq_enc
    rel = RelationEncoder(sequence_encoder=seq,
                          dataset_name="helpdesk",
                          part_name="part_2_5",
                          d_model=128,
                          num_layers=2).to("cpu")

    # 1) 嵌入共享（内存地址相同）
    print("共享嵌入权重:", seq.act_embed.weight.data_ptr() == rel.act_embed.weight.data_ptr())

    # 2) 前向输出形状
    active = torch.tensor([seq.word2idx["Assign_seriousness"], seq.word2idx["Take_in_charge_ticket"]])
    H = rel(active)
    print("输出形状:", H.shape)   # 期望 (2, vocab_size, 128)

    # 3) 邻接矩阵归一化
    A = rel.A
    word2idx = seq.word2idx
    print("边是否对应(应该等于边权重)：", rel.A[word2idx["Assign_seriousness"], word2idx["Take_in_charge_ticket"]])
    row_sum = A.sum(dim=1)
    print("行和最大/最小:", row_sum.max().item(), row_sum.min().item())

    loss = H.sum()
    loss.backward()

    # 确认共享嵌入有梯度
    print("act_embed grad is None:", rel.act_embed.weight.grad is None)
    print("p_act grad norm:", rel.p_act.grad.norm().item())

    