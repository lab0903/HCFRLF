import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import time
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Any
from datetime import datetime

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import yaml
import json
import random
import numpy as np

from models.encoders.sequence_encoder import SequenceEncoder
from models.fusion3 import NextStepPredictor

@dataclass
class GlobalConfig:
    device: str = "cuda"
    num_workers: int = 0
    num_workers_marking: int | None = None  # 新增
    seed: int = 42
    log_dir: str = "logs"
    d_model: int = 36
    d_seq: int = 36
    d_rel: int = 36
    d_common: int = 36

@dataclass
class DatasetConfig:
    enabled: bool = True
    batch_size: int = 64
    num_epochs: int = 5
    learning_rate: float = 1e-3
    weight_decay: float = 0
    lambda_align: float = 0.01
    gamma: float = 0.5
    #use_distance_attn: bool = False
    # === 新增：序列 Transformer 相关超参 ===
    n_layers: int = 2
    n_heads: int = 4
    ff_dim: int = 128
    dropout: float = 0.1
    hidden_dim: int = 64
    # 新增：融合方式配置
    fusion_type: str = "default"  # "default" 或 "cross_attention"
    fusion_num_heads: int = 4  # 交叉注意力头数
    fusion_dropout: float = 0.1  # 融合模块dropout
    # === 新增：早停策略配置 ===
    early_stopping: bool = False  # 是否启用早停
    early_stopping_patience: int = 5  # 早停耐心值（多少个epoch不提升就停止）
    early_stopping_min_delta: float = 0.0001  # 最小提升阈值
    # === 新增：学习率调度器配置 ===
    lr_scheduler_type: str = "none"  # "none", "cosine", "step", "plateau"
    lr_scheduler_params: dict = None  # 调度器特定参数（如未指定则使用默认值）

def format_secs(secs: float) -> str:
    secs = int(secs)
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_device(device_preference: str = "auto") -> torch.device:
    
    if device_preference == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
            print(f"使用 GPU 加速: CUDA (设备: {torch.cuda.get_device_name(0)})")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
            print(f"使用 GPU 加速: MPS (Apple Silicon)")
        else:
            device = torch.device("cpu")
            print(f"使用 CPU（未检测到 GPU）")
    elif device_preference == "cuda":
        if torch.cuda.is_available():
            device = torch.device("cuda")
            print(f"使用 GPU 加速: CUDA (设备: {torch.cuda.get_device_name(0)})")
        else:
            device = torch.device("cpu")
            print(f"警告: 请求使用 CUDA 但不可用，回退到 CPU")
    elif device_preference == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
            print(f"使用 GPU 加速: MPS (Apple Silicon)")
        else:
            device = torch.device("cpu")
            print(f"警告: 请求使用 MPS 但不可用，回退到 CPU")
    elif device_preference == "cpu":
        device = torch.device("cpu")
        print(f"使用 CPU")
    else:
        print(f"警告: 未知设备偏好 '{device_preference}'，使用自动选择")
        return get_device("auto")
    
    return device

def load_config(path: str) -> Tuple[GlobalConfig, Dict[str, DatasetConfig]]:
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config 文件不存在: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    global_raw = raw.get("global", {}) or {}
    global_cfg = GlobalConfig(
        device=global_raw.get("device", "cpu"),
        num_workers=int(global_raw.get("num_workers", 0)),
        num_workers_marking=global_raw.get("num_workers_marking"),  # 新增
        seed=int(global_raw.get("seed", 42)),
        log_dir=str(global_raw.get("log_dir", "logs")),
        d_model=int(global_raw.get("d_model", 128)),
        d_seq=int(global_raw.get("d_seq", 128)),
        d_rel=int(global_raw.get("d_rel", 128)),
        d_common=int(global_raw.get("d_common", 128)),)

    datasets_cfg: Dict[str, DatasetConfig] = {}
    for name, d_raw in (raw.get("datasets") or {}).items():
        d_raw = d_raw or {}
        datasets_cfg[name] = DatasetConfig(
            enabled=bool(d_raw.get("enabled", True)),
            batch_size=int(d_raw.get("batch_size", 64)),
            num_epochs=int(d_raw.get("num_epochs", 5)),
            learning_rate=float(d_raw.get("learning_rate", 1e-3)),
            weight_decay=float(d_raw.get("weight_decay", 1e-5)),
            lambda_align=float(d_raw.get("lambda_align", 0.01)),
            gamma=float(d_raw.get("gamma", 0.5)),
            
            n_layers=int(d_raw.get("n_layers", 2)),
            n_heads=int(d_raw.get("n_heads", 4)),
            ff_dim=int(d_raw.get("ff_dim", 256)),
            dropout=float(d_raw.get("dropout", 0.1)),
            hidden_dim=int(d_raw.get("hidden_dim", 64)),
            fusion_type=str(d_raw.get("fusion_type", "default")),
            fusion_num_heads=int(d_raw.get("fusion_num_heads", 4)),
            fusion_dropout=float(d_raw.get("fusion_dropout", 0.1)),
            early_stopping=bool(d_raw.get("early_stopping", False)),
            early_stopping_patience=int(d_raw.get("early_stopping_patience", 5)),
            early_stopping_min_delta=float(d_raw.get("early_stopping_min_delta", 0.0001)),
            lr_scheduler_type=str(d_raw.get("lr_scheduler_type", "none")),
            lr_scheduler_params=d_raw.get("lr_scheduler_params", None),
            )
            

    return global_cfg, datasets_cfg

def get_fold_config(test_id: int) -> Tuple[List[int], int, str]:
    if test_id == 1:
        return [2, 3, 4, 5], 1, "part_2_5"
    if test_id == 2:
        return [1, 3, 4, 5], 2, "part_1_part_3_5"
    if test_id == 3:
        return [1, 2, 4, 5], 3, "part_1_2_part_4_5"
    if test_id == 4:
        return [1, 2, 3, 5], 4, "part_1_3_part_5"
    if test_id == 5:
        return [1, 2, 3, 4], 5, "part_1_4"
    raise ValueError(f"test_id 必须在 1~5 之间，当前为 {test_id}")

class PrefixDataset(Dataset):
    def __init__(self, dataset_name: str, part_ids: List[int], debug: bool = False, d_model: int = 128) -> None:
        super().__init__()
        self.dataset_name = dataset_name
        self.root = Path("data/datasets") / dataset_name / "processed"
        self.debug = debug

        # 读取 metadata，获得 y_word_dict 作为标签空间
        metadata_path = self.root / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"缺少 metadata.json: {metadata_path}")
        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)

        # y_word_dict: 显式事件 -> 索引（用于 next_act）
        self.y_word_dict: Dict[str, int] = metadata["y_word_dict"]

        # 构建 DataFrame
        dfs: List[pd.DataFrame] = []
        for pid in part_ids:
            csv_path = self.root / "train_test" / f"part_{pid}.csv"
            if not csv_path.is_file():
                raise FileNotFoundError(f"缺少前缀文件: {csv_path}")
            df = pd.read_csv(csv_path)
            dfs.append(df)
        
        self.data = pd.concat(dfs, ignore_index=True)

        # 预建 SequenceEncoder 的词典，以便把 prefix / next_act 映射到索引
        self.seq_encoder = SequenceEncoder(dataset_name=dataset_name, d_model=d_model)
        self.word2idx = self.seq_encoder.word2idx
        self.unk_idx = self.seq_encoder.unk_idx
        # 创建反向映射：索引 -> 标签文本
        self.idx_to_label = {int(v): k for k, v in self.y_word_dict.items()}

    def __len__(self) -> int:
        return len(self.data)

    def _last_event_idx(self, prefix: str) -> int:
        if not isinstance(prefix, str) or not prefix.strip():
            return self.unk_idx
        events = prefix.strip().split()
        last = events[-1]
        return self.word2idx.get(last, self.unk_idx)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.data.iloc[idx]
        prefix = str(row["prefix"])
        next_act = str(row["next_act"])
        case_id = str(row["Case id"])  # 添加Case id

        # label: 使用 y_word_dict 空间
        if next_act not in self.y_word_dict:
            raise KeyError(f"next_act '{next_act}' 不在 y_word_dict 中")
        label_idx = int(self.y_word_dict[next_act])

        # active_event：使用 prefix 最后一个事件在 SequenceEncoder 词表中的索引
        active_idx = self._last_event_idx(prefix)

        # 添加验证信息
        if self.debug:
            print(f"Sample {idx}:")
            print(f"  Prefix: {prefix}")
            print(f"  Next act (text): {next_act}")
            print(f"  Label idx of NEXT_ACT in y_word_dict: {label_idx}")
            print(f"  Mapped back: {self.idx_to_label.get(label_idx, 'UNKNOWN')}")

        return {
            "prefix": prefix,
            "label": label_idx,
            "active_event": active_idx,
            "case_id": case_id,  # 添加Case id
            "next_act_text": next_act if self.debug else None
        }

def collate_batch(batch: List[Dict[str, Any]]) -> Tuple[List[str], torch.LongTensor, torch.LongTensor, List[str]]:
    prefixes = [b["prefix"] for b in batch]
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    active_events = torch.tensor([b["active_event"] for b in batch], dtype=torch.long)
    case_ids = [b["case_id"] for b in batch]  # 添加Case id列表
    return prefixes, active_events, labels, case_ids

def build_dataloader(
    dataset_name: str,
    part_ids: List[int],
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    debug: bool = False,
    d_model: int = 128,) -> DataLoader:
    ds = PrefixDataset(dataset_name=dataset_name, part_ids=part_ids, debug=debug, d_model=d_model)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_batch,
        pin_memory=True,  
        persistent_workers=True if num_workers > 0 else False,  
        prefetch_factor=2 if num_workers > 0 else None, 
    )

def build_model(
    dataset_name: str,
    combo_name: str,
    num_classes: int,
    ds_cfg: DatasetConfig,
    device: torch.device,
    global_cfg: GlobalConfig, 
    ) -> nn.Module:
    model = NextStepPredictor(
            dataset_name=dataset_name,
            part_name=combo_name,
            num_classes=num_classes,
            d_model=global_cfg.d_model,
            hidden_mlp=2 * ds_cfg.hidden_dim,
            rho=0.3,
            lambda_rel=0.5,
            lambda_model=1.0,
            lambda_c=1.0,
            lambda_reg=1.0,
            eps=1e-6,
            tau=0.5,
            use_distance_attn=False,
            n_heads=ds_cfg.n_heads,
            ff_dim=ds_cfg.ff_dim,
            n_layers=ds_cfg.n_layers,
            dropout=ds_cfg.dropout,
            num_layers_gnn=2,
            num_workers_marking=global_cfg.num_workers_marking,
        )
    return model.to(device)

def load_markings_from_file(
    dataset_name: str, 
    marking_filename: str, 
    prefixes: List[str], 
    case_ids: List[str]
    ) -> Tuple[List[List[int]], List[List[int]]]:
    marking_path = Path("data/datasets") / dataset_name / "marking" / marking_filename
    if not marking_path.is_file():
        raise FileNotFoundError(f"未找到marking文件: {marking_path}")
    
    marking_df = pd.read_csv(marking_path)
    marking_dict = {}
    for _, row in marking_df.iterrows():
        key = (str(row["Case id"]), str(row["prefix"]))
        M_str = str(row["M"])
        V_str = str(row["V"])
        M_list = [int(x) for x in M_str.split()]
        V_list = [int(x) for x in V_str.split()]
        marking_dict[key] = (M_list, V_list)
    
    M_list = []
    V_list = []
    for prefix, case_id in zip(prefixes, case_ids):
        key = (case_id, prefix)
        if key in marking_dict:
            M, V = marking_dict[key]
            M_list.append(M)
            V_list.append(V)
        else:
            raise KeyError(f"未找到标识: Case id={case_id}, prefix={prefix}")
    
    return M_list, V_list

def preload_markings(
    dataset_name: str, 
    marking_filename: str
    ) -> Dict[Tuple[str, str], Tuple[List[int], List[int]]]:
    marking_path = Path("data/datasets") / dataset_name / "marking" / marking_filename
    if not marking_path.is_file():
        raise FileNotFoundError(f"未找到marking文件: {marking_path}")
    marking_df = pd.read_csv(marking_path)
    
    marking_dict = {}
    for _, row in marking_df.iterrows():
        key = (str(row["Case id"]), str(row["prefix"]))
        M_str = str(row["M"])
        V_str = str(row["V"])
        M_list = [int(x) for x in M_str.split()]
        V_list = [int(x) for x in V_str.split()]
        marking_dict[key] = (M_list, V_list)
    
    return marking_dict

def get_markings_from_cache(
    marking_dict: Dict[Tuple[str, str], Tuple[List[int], List[int]]],
    prefixes: List[str],
    case_ids: List[str]
    ) -> Tuple[List[List[int]], List[List[int]]]:
    M_list = []
    V_list = []
    for prefix, case_id in zip(prefixes, case_ids):
        key = (case_id, prefix)
        if key in marking_dict:
            M, V = marking_dict[key]
            M_list.append(M)
            V_list.append(V)
        else:
            raise KeyError(f"未找到标识: Case id={case_id}, prefix={prefix}")
    
    return M_list, V_list

def create_lr_scheduler(optimizer, scheduler_type: str, num_epochs: int, params: dict = None):
    
    if scheduler_type == "none":
        return None
    
    params = params or {}
    
    if scheduler_type == "cosine":
        T_max = params.get("T_max", num_epochs)
        eta_min = params.get("eta_min", 0.0)
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)
    
    elif scheduler_type == "step":
        step_size = params.get("step_size", num_epochs // 3)
        gamma = params.get("gamma", 0.1)
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    
    elif scheduler_type == "plateau":
        mode = params.get("mode", "max")  # "max" for accuracy, "min" for loss
        factor = params.get("factor", 0.5)
        patience = params.get("patience", 3)
        min_lr = params.get("min_lr", 1e-6)
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=mode, factor=factor, patience=patience, min_lr=min_lr, verbose=True
        )
    
    else:
        raise ValueError(f"未知的学习率调度器类型: {scheduler_type}")

def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    marking_dict: Dict[Tuple[str, str], Tuple[List[int], List[int]]] = None,
    ) -> float:
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for prefixes, active_events, labels, case_ids in dataloader:
            prefixes = list(prefixes)
            active_events = active_events.to(device)
            labels = labels.to(device)
        
            graph_state = None
            if (marking_dict is not None and hasattr(model, 'use_model_encoder') 
                    and model.use_model_encoder and hasattr(model, 'model_encoder')):
                    M_list, V_list = get_markings_from_cache(marking_dict, prefixes, case_ids)
                    device_tensor = next(model.parameters()).device
                    M = torch.tensor(M_list, dtype=torch.long, device=device_tensor)
                    V = torch.tensor(V_list, dtype=torch.long, device=device_tensor)
                    graph_state = {'M': M, 'V': V}
            out = model(prefixes, active_events, graph_state=graph_state, labels=None)    
            
            probs = out["probs"]
            preds = probs.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.numel()
    
    accuracy = correct / total if total > 0 else 0.0
    return accuracy

def train_one_fold(
    dataset_name: str,
    test_id: int,
    global_cfg: GlobalConfig,
    ds_cfg: DatasetConfig,
    debug: bool = False,
    ) -> float:
    train_parts, test_part, combo_name = get_fold_config(test_id)
    print(f"=== 数据分割: {combo_name} ===")
    
    device = get_device(global_cfg.device)

    metadata_path = Path("data/datasets") / dataset_name / "processed" / "metadata.json"
    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    num_classes = len(metadata["y_word_dict"])

    y_word_dict: Dict[str, int] = metadata["y_word_dict"]
    idx_to_label_y = {int(v): k for k, v in y_word_dict.items()}

    # 测试集DataLoader（保持不变）
    test_loader = build_dataloader(
        dataset_name=dataset_name,
        part_ids=[test_part],
        batch_size=ds_cfg.batch_size,
        num_workers=global_cfg.num_workers,
        shuffle=False,
        debug=debug,
        d_model=global_cfg.d_model,
    )

    model = build_model(dataset_name, combo_name, num_classes, ds_cfg, device, global_cfg=global_cfg)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=ds_cfg.learning_rate,
        weight_decay=ds_cfg.weight_decay,
    )

    lr_scheduler = create_lr_scheduler(
        optimizer, 
        ds_cfg.lr_scheduler_type, 
        ds_cfg.num_epochs,
        ds_cfg.lr_scheduler_params
    )

    train_marking_dict = None
    test_marking_dict = None
    
    train_dataset_full = PrefixDataset(
        dataset_name=dataset_name, 
        part_ids=train_parts, 
        debug=debug, 
        d_model=global_cfg.d_model
    )
    val_size = int(len(train_dataset_full) * 0.2)  
    train_size = len(train_dataset_full) - val_size
    train_dataset, val_dataset = random_split(
        train_dataset_full, [train_size, val_size],
        generator=torch.Generator().manual_seed(global_cfg.seed)
    )
    

    train_loader = DataLoader(
        train_dataset,
        batch_size=ds_cfg.batch_size,
        shuffle=True,
        num_workers=global_cfg.num_workers,
        collate_fn=collate_batch,
        pin_memory=True,
        persistent_workers=True if global_cfg.num_workers > 0 else False,
        prefetch_factor=2 if global_cfg.num_workers > 0 else None,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=ds_cfg.batch_size,
        shuffle=False,
        num_workers=global_cfg.num_workers,
        collate_fn=collate_batch,
        pin_memory=True,
        persistent_workers=True if global_cfg.num_workers > 0 else False,
        prefetch_factor=2 if global_cfg.num_workers > 0 else None,
    )
    
    model.train()
    epoch_durations: list[float] = []

    best_val_acc = 0.0
    best_model_state = None
    patience_counter = 0
    best_epoch = 0
    
    for epoch in range(ds_cfg.num_epochs):
        start_time = time.time()
        total_loss = 0.0
        total_batches = 0
        for prefixes, active_events, labels, case_ids in train_loader:  # 添加case_ids
            prefixes = list(prefixes)
            active_events = active_events.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            graph_state = None
            if (train_marking_dict is not None and hasattr(model, 'use_model_encoder') 
                    and model.use_model_encoder and hasattr(model, 'model_encoder')):
                    M_list, V_list = get_markings_from_cache(
                        train_marking_dict,
                        prefixes, 
                        case_ids
                    )
                    device_tensor = next(model.parameters()).device
                    M = torch.tensor(M_list, dtype=torch.long, device=device_tensor)
                    V = torch.tensor(V_list, dtype=torch.long, device=device_tensor)
                    graph_state = {'M': M, 'V': V}
            out = model(prefixes, active_events, graph_state=graph_state, labels=labels)    
            loss = out["loss"]
            loss.backward()
            optimizer.step()

            total_loss += float(loss.detach().cpu())
            total_batches += 1

    

        avg_loss = total_loss / max(1, total_batches)
 
        val_acc = evaluate_model(model, val_loader, device, train_marking_dict)
        current_lr = optimizer.param_groups[0]['lr']

        improved = False
        if ds_cfg.early_stopping:
            if val_acc > best_val_acc + ds_cfg.early_stopping_min_delta:
                best_val_acc = val_acc
                best_epoch = epoch + 1
                patience_counter = 0
                improved = True
                # 保存最佳模型状态
                best_model_state = {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict().copy(),
                    'optimizer_state_dict': optimizer.state_dict().copy(),
                    'val_acc': val_acc,
                }
            else:
                patience_counter += 1
        else:
            # 即使不启用早停，也跟踪最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch + 1
                best_model_state = {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict().copy(),
                    'optimizer_state_dict': optimizer.state_dict().copy(),
                    'val_acc': val_acc,
                }


        if lr_scheduler is not None:
            if ds_cfg.lr_scheduler_type == "plateau":
                lr_scheduler.step(val_acc)
            else:
                lr_scheduler.step()


        duration = time.time() - start_time
        epoch_durations.append(duration)
        done = epoch + 1
        remaining_epochs = ds_cfg.num_epochs - done
        avg_epoch = sum(epoch_durations) / len(epoch_durations)
        eta_secs = avg_epoch * remaining_epochs

        print(
            f"[{dataset_name}] fold {test_id} epoch {done}/{ds_cfg.num_epochs} "
            f"- train loss: {avg_loss:.4f} "
            f"- val acc: {val_acc:.4f} "
            f"- lr: {current_lr:.6f} "
            f"- eta: {format_secs(eta_secs)}"
        )
        
        if ds_cfg.early_stopping and improved:
            print(f"  ✓ 验证准确率提升！当前最佳: {best_val_acc:.4f} (epoch {best_epoch})")
        
        if ds_cfg.early_stopping and patience_counter >= ds_cfg.early_stopping_patience:
            print(f"  早停触发！验证准确率连续 {ds_cfg.early_stopping_patience} 个epoch未提升")
            print(f"  最佳验证准确率: {best_val_acc:.4f} (epoch {best_epoch})")
            break

    if best_model_state is not None:
        print(f"  加载最佳模型 (epoch {best_epoch}, val_acc: {best_val_acc:.4f})")
        model.load_state_dict(best_model_state['model_state_dict'])
    else:
        print(f"  警告：未找到最佳模型，使用最后一个epoch的模型")

    # 测试
    model.eval()
    correct = 0  # baseline
    total = 0


    test_marking_filename = f"part_{test_part}.csv"
    
    with torch.no_grad():
        for batch_idx, (prefixes, active_events, labels, case_ids) in enumerate(test_loader):  # 添加case_ids
            prefixes = list(prefixes)
            active_events = active_events.to(device)
            labels = labels.to(device)
            graph_state = None
            if (test_marking_dict is not None and hasattr(model, 'use_model_encoder') 
                    and model.use_model_encoder and hasattr(model, 'model_encoder')):
                    M_list, V_list = get_markings_from_cache(
                        test_marking_dict,
                        prefixes, 
                        case_ids
                    )
                    device = next(model.parameters()).device
                    M = torch.tensor(M_list, dtype=torch.long, device=device)
                    V = torch.tensor(V_list, dtype=torch.long, device=device)
                    graph_state = {'M': M, 'V': V}
            out = model(prefixes, active_events, graph_state=graph_state, labels=None)    

            probs = out["probs"]
            preds = probs.argmax(dim=-1)

        correct += (preds == labels).sum().item()
        total += labels.numel()

    acc = correct / total if total > 0 else 0.0
    print(f"[{dataset_name}] fold {test_id} accuracy: {acc:.4f} ({correct}/{total})")

    return acc

def run_for_dataset(
    dataset_name: str,
    global_cfg: GlobalConfig,
    ds_cfg: DatasetConfig,
    debug: bool = False,
    ) -> None:
    if not ds_cfg.enabled:
        print(f"跳过数据集 {dataset_name}（enabled = False）")
        return

    print(f"=== 运行数据集: {dataset_name} ===")

    accs: List[float] = []
    for test_id in range(1, 6):
        acc = train_one_fold(dataset_name, test_id, global_cfg, ds_cfg, debug)
        accs.append(acc)

    if accs:
        mean_acc = float(np.mean(accs))
        std_acc = float(np.std(accs))
    print(f"[{dataset_name}] 5-fold acc: {accs}, mean={mean_acc:.4f}, std={std_acc:.4f}")
       
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Process prediction training/testing entry.")
    parser.add_argument("--config", type=str, default="config.yaml", help="配置文件路径（YAML）",)
    parser.add_argument("--datasets", type=str, default="", help="仅运行指定数据集，逗号分隔，例如: helpdesk,env_permit；为空则运行配置文件中所有 enabled 的数据集",)

    return parser.parse_args()

def main() -> None:
    args = parse_args()
    global_cfg, datasets_cfg = load_config(args.config)
    set_random_seed(global_cfg.seed)
    
    
    try:
        selected_names: List[str] | None = None
        if args.datasets:
            selected_names = [name.strip() for name in args.datasets.split(",") if name.strip()]

        for name, ds_cfg in datasets_cfg.items():
            if selected_names is not None and name not in selected_names:
                continue
            run_for_dataset(name, global_cfg, ds_cfg)
        
        print(f"\n测试结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
    finally:
        print("End.")

if __name__ == "__main__":
    main()