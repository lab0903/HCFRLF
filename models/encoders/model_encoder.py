import json
from pathlib import Path
from typing import List, Sequence, Tuple, Dict
import pickle
from multiprocessing import Pool, cpu_count

import torch
from torch import nn

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from models.encoders.sequence_encoder import SequenceEncoder

from utils.petri_net_tools import read_pnml, compute_markings_from_prefix, Place, Transition, PetriNet

def _compute_marking_worker(args):
    petri_net, prefix, metadata_path = args
    M, V = compute_markings_from_prefix(petri_net, prefix or "", metadata_path)
    return M.to_list(), V.to_list()

class StateAwareBipartiteGNN(nn.Module):
    def __init__(
        self,
        dataset_name: str,
        part_name: str,
        sequence_encoder: SequenceEncoder,
        d_model: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        max_token: int = 10,
        device: str | None = None,
        num_workers_marking: int | None = None,  # 新增：标识计算的并行worker数
    ) -> None:
        super().__init__()
        self.dataset_name = dataset_name
        self.part_name = part_name
        self.metadata_path = Path("data/datasets") / dataset_name / "processed/metadata.json"
        self.d_model = d_model
        self.num_layers = num_layers
        self.max_token = max_token

        self.seq_encoder = sequence_encoder
        self.act_embed = sequence_encoder.act_embed
        self.word2idx = sequence_encoder.word2idx
        self.unk_idx = sequence_encoder.unk_idx

        # 设置并行worker数量
        if num_workers_marking is None:
            # 默认使用 CPU 核心数的一半（避免过度占用）
            self.num_workers_marking = max(1, cpu_count() // 2)
        else:
            self.num_workers_marking = max(1, num_workers_marking)

        # 1) 载入 Petri 网
        pnml_path = Path("data/datasets") / dataset_name / "petri_net" / f"{part_name}.pnml"
        self.petri_net: PetriNet = read_pnml(str(pnml_path))
        self.num_places = len(self.petri_net.places)
        self.num_trans = len(self.petri_net.transitions)

        # 预序列化 metadata_path 字符串（避免 Path 对象序列化问题）
        self.metadata_path_str = str(self.metadata_path)

        # 3) Place token 编码：marking_M、marking_V 分别线性投影再相加
        self.place_m_embed = nn.Embedding(num_embeddings=max_token + 1, embedding_dim=d_model)
        self.place_v_embed = nn.Embedding(num_embeddings=max_token + 1, embedding_dim=d_model)

        # 4) 消息线性层
        self.t2p = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(num_layers)])
        self.p2t = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(num_layers)])

        # 5) GRUCell 更新
        self.gru_p = nn.ModuleList([nn.GRUCell(d_model, d_model) for _ in range(num_layers)])
        self.gru_t = nn.ModuleList([nn.GRUCell(d_model, d_model) for _ in range(num_layers)])

        # 6) 输出注意力
        self.proj_out = nn.Linear(d_model, d_model)
        self.att_vec = nn.Parameter(torch.randn(d_model))
        self.att_bias = nn.Parameter(torch.zeros(1))
        self.dropout = nn.Dropout(dropout)

        # 预计算邻接（前集）
        self.place_preset = self._build_place_preset()
        self.trans_preset = self._build_trans_preset()

        # 预计算 Transition 的事件 id（用于嵌入）
        self.trans_token_ids = self._build_transition_token_ids()

        self.register_buffer('is_implicit', torch.tensor(
            [self._is_implicit_transition(t, self._load_y_word_dict(self.metadata_path))
            for t in self.petri_net.transitions], dtype=torch.bool
            ))

        if device:
            self.to(device)

    def _build_place_preset(self) -> List[List[int]]: 
        """每个 Place 的前集 Transition 索引列表"""
        place_id_to_idx = {p.id: i for i, p in enumerate(self.petri_net.places)}
        trans_id_to_idx = {t.id: i for i, t in enumerate(self.petri_net.transitions)}
        preset: List[List[int]] = [[] for _ in range(self.num_places)]
        for arc in self.petri_net.arcs:
            if arc.target in place_id_to_idx and arc.source in trans_id_to_idx:
                p_idx = place_id_to_idx[arc.target]
                t_idx = trans_id_to_idx[arc.source]
                #print("arc.source: ", arc.source.)
                preset[p_idx].append(t_idx)
        return preset

    def _build_trans_preset(self) -> List[List[int]]:
        """每个 Transition 的前集 Place 索引列表"""
        place_id_to_idx = {p.id: i for i, p in enumerate(self.petri_net.places)}
        trans_id_to_idx = {t.id: i for i, t in enumerate(self.petri_net.transitions)}
        preset: List[List[int]] = [[] for _ in range(self.num_trans)]
        for arc in self.petri_net.arcs:
            if arc.target in trans_id_to_idx and arc.source in place_id_to_idx:
                t_idx = trans_id_to_idx[arc.target]
                p_idx = place_id_to_idx[arc.source]
                preset[t_idx].append(p_idx)
        return preset

    def _build_transition_token_ids(self) -> torch.Tensor:
        y_word_dict = self._load_y_word_dict(self.metadata_path)
        """Transition 名称 -> 事件词表 id；若缺失则用 UNK"""
        word2idx = self.seq_encoder.word2idx
        #pad_idx = self.seq_encoder.pad_idx
        unk_idx = self.seq_encoder.unk_idx

        token_ids = []
        for t in self.petri_net.transitions:
            if self._is_implicit_transition(t, y_word_dict):
                token_ids.append(unk_idx)
            else:
                token_ids.append(word2idx.get(t.name.text))
        return torch.tensor(token_ids, dtype=torch.long)

    # ---------- 前向 ----------

    def forward(self, prefixes: Sequence[str], graph_state: dict | None = None) -> Tuple[torch.Tensor, dict]:
        device = next(self.parameters()).device
        B = len(prefixes)

        # 1) 标识计算（优先使用预计算的 graph_state）
        if graph_state is not None and 'M' in graph_state and 'V' in graph_state:
            # 使用预计算的 marking
            M = graph_state['M'].to(device)  # (B, P)
            V = graph_state['V'].to(device)  # (B, P)
        else:
            # 内部计算 marking
            M_list, V_list = self._batch_markings(prefixes)
            M = torch.tensor(M_list, dtype=torch.long, device=device)  # (B, P)
            V = torch.tensor(V_list, dtype=torch.long, device=device)  # (B, P)
        
        M = M.clamp(max=self.max_token)
        V = V.clamp(max=self.max_token)

        # 2) 节点初始化
        h_p = self.place_m_embed(M) + self.place_v_embed(V)          # (B, P, d)
        trans_tokens = self.trans_token_ids.to(device)               # (T,)
        h_t0 = self.act_embed(trans_tokens)                          # (T, d)
        h_t = h_t0.unsqueeze(0).expand(B, -1, -1).contiguous()       # (B, T, d)

        # 3) 异构消息传递
        for l in range(self.num_layers):
            # T2P
            m_p = torch.zeros(B, self.num_places, self.d_model, device=device)
            h_t_lin = self.t2p[l](h_t)  # (B, T, d)
            #print(self.place_preset)
            for p_idx, t_neighbors in enumerate(self.place_preset):
                if t_neighbors:
                    m_p[:, p_idx] = h_t_lin[:, t_neighbors].sum(dim=1)
            h_p = self._gru_update(self.gru_p[l], h_p, m_p)

            # P2T
            m_t = torch.zeros(B, self.num_trans, self.d_model, device=device)
            h_p_lin = self.p2t[l](h_p)  # (B, P, d)
            for t_idx, p_neighbors in enumerate(self.trans_preset):
                if p_neighbors:
                    m_t[:, t_idx] = h_p_lin[:, p_neighbors].sum(dim=1)
            h_t = self._gru_update(self.gru_t[l], h_t, m_t)

        h_t = self.dropout(h_t)

        # 4) 视角输出（注意力 + 掩码）
        att_in = torch.tanh(self.proj_out(h_t) + self.att_bias)  # (B, T, d)
        scores = torch.einsum("btd,d->bt", att_in, self.att_vec)  # (B, T)

        mask = self._build_enable_mask(M)  # (B, T)
        scores = scores + mask  # 不可使能的置极小
        # 隐式变迁参与消息传递（结构作用保留），但永远不参与输出/池化候选
        implicit_mask = torch.where(self.is_implicit, torch.full_like(scores, -1e9), 0.0)
        scores = scores + implicit_mask  # (B, T)

        alpha = torch.softmax(scores, dim=1)  # (B, T)
        z_model = torch.einsum("bt,btd->bd", alpha, h_t)  # (B, d)

        aux = {"h_p": h_p, "h_t": h_t, "alpha": alpha, "scores": scores}
        return z_model, aux


    def _gru_update(self, cell: nn.GRUCell, h_prev: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """
        h_prev, m: (B, N, d)
        返回: h_new (B, N, d)
        """
        B, N, D = h_prev.shape
        h_new = cell(m.view(B * N, D), h_prev.view(B * N, D))
        return h_new.view(B, N, D)

    def _build_enable_mask(self, M: torch.Tensor) -> torch.Tensor:
        """
        若某 Transition 的所有输入 Place token 均为 0，则 mask 为 -1e9，否则为 0。
        M: (B, P)
        返回: (B, T)
        """
        device = M.device
        mask = torch.full((M.size(0), self.num_trans), -1e9, device=device)
        for t_idx, p_neighbors in enumerate(self.trans_preset):
            if not p_neighbors:
                # 无前集，默认可使能
                mask[:, t_idx] = 0
                continue
            tokens = M[:, p_neighbors].sum(dim=1)  # (B,)
            mask[:, t_idx] = torch.where(tokens > 0, torch.zeros_like(tokens, dtype=torch.float), torch.full_like(tokens, -1e9, dtype=torch.float))
        return mask

    def _batch_markings(self, prefixes: Sequence[str]) -> Tuple[List[List[int]], List[List[int]]]:
        B = len(prefixes)
        
        # 如果batch size很小或只有一个worker，使用串行版本（避免进程创建开销）
        if B <= 1 or self.num_workers_marking <= 1:
            M_list: List[List[int]] = []
            V_list: List[List[int]] = []
            for prefix in prefixes:
                M, V = compute_markings_from_prefix(
                    self.petri_net, prefix or "", self.metadata_path_str
                )
                M_list.append(M.to_list())
                V_list.append(V.to_list())
            return M_list, V_list
        
        # 并行版本：使用进程池
        # 准备参数列表
        args_list = [
            (self.petri_net, prefix or "", self.metadata_path_str)
            for prefix in prefixes
        ]
        
        # 使用进程池并行计算
        # 注意：在 Windows 上需要使用 if __name__ == "__main__" 保护
        try:
            with Pool(processes=self.num_workers_marking) as pool:
                results = pool.map(_compute_marking_worker, args_list)
        except Exception as e:
            # 如果并行失败，回退到串行
            print(f"警告: 并行计算标识失败，回退到串行模式: {e}")
            M_list: List[List[int]] = []
            V_list: List[List[int]] = []
            for prefix in prefixes:
                M, V = compute_markings_from_prefix(
                    self.petri_net, prefix or "", self.metadata_path_str
                )
                M_list.append(M.to_list())
                V_list.append(V.to_list())
            return M_list, V_list
        
        # 解包结果
        M_list = [M for M, V in results]
        V_list = [V for M, V in results]
        return M_list, V_list

    def _load_y_word_dict(self, metadata_path: str) -> Dict[str, int]:
        metadata_file = Path(metadata_path)
        if not metadata_file.exists():
            raise FileNotFoundError(f"metadata.json文件不存在: {metadata_path}")
        with open(metadata_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        return metadata['y_word_dict']

    def _is_implicit_transition(self, transition: Transition, y_word_dict: Dict[str, int]) -> bool:
        transition_name = transition.name.text
        return transition_name not in y_word_dict


def load_prefixes(dataset_name: str, part_id: int) -> List[str]:
    """
    从 processed/train_test/part_{part_id}.csv 读取 prefix 列
    """
    csv_path = Path("data/datasets") / dataset_name / "processed/train_test" / f"part_{part_id}.csv"
    df = json.loads(csv_path.read_text())  # 若希望零依赖，可改成 pandas 读取；此处保持简洁占位
    return [row["prefix"] for row in df]


if __name__ == "__main__":
    # 简单自测（需实际存在的数据/模型文件）
    seq_encoder = SequenceEncoder(dataset_name="helpdesk", d_model=128)
    encoder = StateAwareBipartiteGNN(dataset_name="helpdesk", part_name="part_2_5", sequence_encoder=seq_encoder, d_model=128, num_layers=2).to("cpu")
    prefixes = ["Assign_seriousness Take_in_charge_ticket", "Assign_seriousness Wait Take_in_charge_ticket Wait Take_in_charge_ticket Resolve_ticket Take_in_charge_ticket Wait Take_in_charge_ticket Resolve_ticket Take_in_charge_ticket Wait Take_in_charge_ticket Resolve_ticket"]
    z, aux = encoder(prefixes)
    print("z shape:", z.shape)           # 期望 (B, d_model)
    print("alpha shape:", aux["alpha"].shape)  # (B, num_transitions)
    print("alpha row sums:", aux["alpha"].sum(dim=1))  # 接近 1
    print("any nan:", torch.isnan(z).any().item())