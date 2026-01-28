import argparse
import pandas as pd
import json
import numpy as np
import ast
from pathlib import Path
from collections import Counter
from typing import Dict, Tuple, Optional, Set

# 统计event_log.csv中每个Case序列的紧邻关系出现次数
def count_adjacent_relations(dataset_name: str, case_ids_filter: Optional[Set[str]] = None) -> Dict[Tuple[str, str], int]:
 
    dataset_dir = Path("data/datasets") / dataset_name
    event_log_path = dataset_dir / "processed" / "event_log.csv"
    metadata_path = dataset_dir / "processed" / "metadata.json"
    
    # 检查文件是否存在
    if not event_log_path.is_file():
        raise FileNotFoundError(f"未找到事件日志文件: {event_log_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"未找到元数据文件: {metadata_path}")
    
    # 读取metadata.json，获取y_word_dict
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    y_word_dict = metadata.get("y_word_dict", {})
    # 获取y_word_dict中所有有效的事件名称（作为集合，便于快速查找）
    valid_events = set(y_word_dict.keys())
    
    # 读取event_log.csv
    df = pd.read_csv(event_log_path)
    
    # 如果提供了case_ids_filter，则过滤数据
    if case_ids_filter is not None:
        df = df[df["Case id"].isin(case_ids_filter)]
    
    # 用于统计紧邻关系的计数器
    adjacent_relations = Counter()
    
    # 遍历每个Case
    for _, row in df.iterrows():
        case_id = row["Case id"]
        sequence_str = row["sequence"]
        
        # 解析序列字符串为列表
        try:
            sequence = ast.literal_eval(sequence_str)
        except (ValueError, SyntaxError) as e:
            print(f"警告: Case {case_id} 的序列解析失败: {sequence_str}")
            continue
        
        # 提取紧邻关系
        # 对于序列 ['A', 'T', 'R', 'C']，提取 (A, T), (T, R), (R, C)
        for i in range(len(sequence) - 1):
            prev_event = sequence[i]
            next_event = sequence[i + 1]
            
            # 只统计在y_word_dict中出现的事件
            if prev_event in valid_events and next_event in valid_events:
                adjacent_relations[(prev_event, next_event)] += 1
    
    # 转换为普通字典并返回
    return dict(adjacent_relations)

# 打印紧邻关系
def print_adjacent_relations(dataset_name: str) -> None:
    """
    统计并打印紧邻关系
    
    参数:
        dataset_name: 数据集名称
    """
    relations = count_adjacent_relations(dataset_name)
    
    print(f"\n数据集 '{dataset_name}' 的紧邻关系统计:")
    print("=" * 60)
    
    # 按出现次数降序排序
    sorted_relations = sorted(relations.items(), key=lambda x: x[1], reverse=True)
    
    for (prev_event, next_event), count in sorted_relations:
        print(f"({prev_event}, {next_event}): {count} 次")
    
    print(f"\n总计: {len(relations)} 种不同的紧邻关系")
    print(f"总出现次数: {sum(relations.values())} 次")

# 计算依赖性分数D矩阵
def calculate_dependency_scores(relations: Dict[Tuple[str, str], int], 
                                event_list: list,
                                beta: int = 1) -> np.ndarray:
    """
    计算依赖性分数D矩阵
    
    参数:
        relations: 紧邻关系字典，键为(src, dst)元组，值为计数
        event_list: 事件列表，用于构建矩阵索引
    
    返回:
        D矩阵，形状为(len(event_list), len(event_list))
    """
    n = len(event_list)
    event_to_idx = {event: idx for idx, event in enumerate(event_list)}
    
    # 构建频率矩阵F
    F = np.zeros((n, n))
    for (src, dst), count in relations.items():
        if src in event_to_idx and dst in event_to_idx:
            i = event_to_idx[src]
            j = event_to_idx[dst]
            F[i, j] = count
    
    # 计算依赖性分数D
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            F_ij = F[i, j]  # src指向dst的计数
            F_ji = F[j, i]  # dst指向src的计数
            
            if F_ij != F_ji:
                # 当F_ij不等于F_ji时
                D[i, j] = (F_ij - F_ji) / (F_ij + F_ji + beta)
            elif i == j:
                # 当F_ij等于F_ji时
                if F_ij > 0:
                    D[i, j] = F_ij / (F_ij + 1)
                else:
                    D[i, j] = 0
    
    return D, F

# 构造概率转移矩阵A
def construct_probability_transition_matrix(D: np.ndarray, F: np.ndarray, 
                                            threshold: float = 0.0, 
                                            epsilon: float = 1e-8) -> np.ndarray:
    """
    构造概率转移矩阵A
    
    参数:
        D: 依赖性分数矩阵
        F: 频率矩阵
        threshold: 阈值τ，用于过滤
        epsilon: 小常数，防止除零
    
    返回:
        A矩阵，概率转移矩阵
    """
    n = D.shape[0]
    
    # 计算 Ã_ij = ReLU(D_ij - τ) · F_ij
    # ReLU(x) = max(0, x)
    #print("tau: ", threshold)
    A_tilde = np.maximum(0, D - threshold) * F
    
    # 计算 A_ij = Ã_ij / (Σ_{k=1}^{|A|} Ã_ik + ε)
    # 对每一行进行归一化
    row_sums = np.sum(A_tilde, axis=1, keepdims=True) + epsilon
    #print("A_sum: ", row_sums)
    A = A_tilde / row_sums
    
    return A

# 根据数据集中紧邻关系的分布情况，自动调整参数threshold和beta
def auto_adjust_parameters(relations: Dict[Tuple[str, str], int], 
                           event_list: list) -> Tuple[float, int]:
    """
    根据数据集中紧邻关系的分布情况，自动调整参数threshold和beta
    
    参数:
        relations: 紧邻关系字典，键为(src, dst)元组，值为计数
        event_list: 事件列表，用于构建矩阵索引
    
    返回:
        (threshold, beta) 元组
    """
    if not relations:
        # 如果没有关系，返回默认值
        return 0.0, 1
    
    n = len(event_list)
    event_to_idx = {event: idx for idx, event in enumerate(event_list)}
    
    # 构建频率矩阵F
    F = np.zeros((n, n))
    for (src, dst), count in relations.items():
        if src in event_to_idx and dst in event_to_idx:
            i = event_to_idx[src]
            j = event_to_idx[dst]
            F[i, j] = count
    
    # 1. 分析频率特征：判断是高频率还是低频率
    non_zero_F = F[F > 0]
    if len(non_zero_F) == 0:
        return 0.1, 3
    
    median_F = np.median(non_zero_F)
    mean_F = np.mean(non_zero_F)
    high_freq_ratio = np.sum(non_zero_F > 10) / len(non_zero_F)
    low_freq_ratio = np.sum(non_zero_F <= 5) / len(non_zero_F)
    
    is_high_frequency = high_freq_ratio > 0.5 or median_F > 10
    is_low_frequency = low_freq_ratio > 0.5 or median_F <= 5
    
    # 2. 分析图密度：计算实际边数 / 可能的最大边数
    num_edges = np.sum(F > 0)
    max_possible_edges = n * n  # 有向图，包括自环
    graph_density = num_edges / max_possible_edges if max_possible_edges > 0 else 0
    
    is_dense = graph_density > 0.3
    is_sparse = graph_density < 0.1
    
    # 3. 分析并发性：计算F_ij和F_ji的相似度
    # 对于每个非零的F_ij，检查对应的F_ji
    concurrent_pairs = 0
    total_pairs = 0
    F_diff_ratios = []
    
    for i in range(n):
        for j in range(n):
            if i != j and F[i, j] > 0:  # 排除自环
                F_ij = F[i, j]
                F_ji = F[j, i]
                total_pairs += 1
                
                if F_ji > 0:
                    # 计算相对差异
                    if F_ij + F_ji > 0:
                        diff_ratio = abs(F_ij - F_ji) / (F_ij + F_ji)
                        F_diff_ratios.append(diff_ratio)
                        # 如果差异小于20%，认为是并发关系
                        if diff_ratio < 0.2:
                            concurrent_pairs += 1
    
    concurrent_ratio = concurrent_pairs / total_pairs if total_pairs > 0 else 0
    is_high_concurrency = concurrent_ratio > 0.3
    
    # 4. 分析顺序性：计算D_ij的分布（需要先计算D）
    # 临时计算D矩阵用于分析（使用beta=1）
    D_temp = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            F_ij = F[i, j]
            F_ji = F[j, i]
            
            if F_ij != F_ji:
                D_temp[i, j] = (F_ij - F_ji) / (F_ij + F_ji + 1)
            elif i==j:
                if F_ij > 0:
                    D_temp[i, j] = F_ij / (F_ij + 1)
    
    # 计算D的分布特征
    non_zero_D = D_temp[D_temp != 0]
    if len(non_zero_D) > 0:
        # 计算偏度（skewness）：正偏表示右偏，负偏表示左偏
        mean_D = np.mean(non_zero_D)
        std_D = np.std(non_zero_D)
        if std_D > 0:
            # 简化的偏度计算：使用中位数和均值的比较
            median_D = np.median(non_zero_D)
            skewness_approx = (mean_D - median_D) / std_D if std_D > 0 else 0
            is_strong_sequential = skewness_approx > 0.3  # 右偏
        else:
            is_strong_sequential = False
    else:
        is_strong_sequential = False
    
    # 根据特征组合确定参数
    # 优先级：高并发性 > 强顺序性 > 频率/密度
    
    if is_high_concurrency:
        # 高并发性数据集
        threshold = np.random.uniform(0.12, 0.2) if np.random else 0.15
        beta = np.random.randint(3, 6) if np.random else 4
        dataset_type = "高并发性"
    elif is_strong_sequential:
        # 强顺序性数据集
        threshold = np.random.uniform(0.08, 0.12) if np.random else 0.10
        beta = np.random.randint(1, 3) if np.random else 2
        dataset_type = "强顺序性"
    elif is_high_frequency and is_dense:
        # 高频率、稠密数据集
        threshold = np.random.uniform(0.1, 0.15) if np.random else 0.125
        beta = np.random.randint(1, 4) if np.random else 2
        dataset_type = "高频率、稠密"
    elif is_low_frequency and is_sparse:
        # 低频率、稀疏数据集
        threshold = np.random.uniform(0.05, 0.08) if np.random else 0.065
        beta = np.random.randint(5, 11) if np.random else 7
        dataset_type = "低频率、稀疏"
    else:
        # 混合特征或无法明确分类，使用中等参数
        threshold = 0.1
        beta = 3
        dataset_type = "混合特征"
    
    # 打印诊断信息
    print(f"\n数据集特征分析:")
    print(f"  频率特征: 中位数={median_F:.2f}, 均值={mean_F:.2f}, 高频率比例={high_freq_ratio:.2%}, 低频率比例={low_freq_ratio:.2%}")
    print(f"  图密度: {graph_density:.2%} ({num_edges}/{max_possible_edges} 条边)")
    print(f"  并发性: 并发对比例={concurrent_ratio:.2%}")
    if len(non_zero_D) > 0:
        print(f"  顺序性: D均值={np.mean(non_zero_D):.3f}, D中位数={np.median(non_zero_D):.3f}")
    print(f"  判断类型: {dataset_type}")
    print(f"  推荐参数: threshold={threshold:.3f}, beta={beta}")
    
    return threshold, beta

# 处理mining_splits文件夹中的每个文件，统计紧邻关系并保存为CSV
def process_mining_splits(dataset_name: str, threshold: Optional[float] = None, 
                          epsilon: float = 1e-8, beta: Optional[int] = None, 
                          auto_adjust: bool = True) -> None:
    """
    处理mining_splits文件夹中的每个文件，统计紧邻关系并保存为CSV
    
    参数:
        dataset_name: 数据集名称
        threshold: 阈值τ，用于过滤依赖性分数。如果为None且auto_adjust=True，则自动调整
        epsilon: 小常数，防止除零
        beta: beta参数。如果为None且auto_adjust=True，则自动调整
        auto_adjust: 是否自动调整参数
    """
    dataset_dir = Path("data/datasets") / dataset_name
    mining_splits_dir = dataset_dir / "mining_splits"
    graph_dir = dataset_dir / "event_relation_graph"
    graph_dir.mkdir(parents=True, exist_ok=True) 
    D_dir = dataset_dir / "event_relation_graph" / "D_graph"
    D_dir.mkdir(parents=True, exist_ok=True) 
    
    # 检查mining_splits文件夹是否存在
    if not mining_splits_dir.is_dir():
        raise FileNotFoundError(f"未找到mining_splits文件夹: {mining_splits_dir}")
    
    # 获取所有CSV文件
    csv_files = list(mining_splits_dir.glob("*.csv"))
    
    if not csv_files:
        print(f"警告: 在 {mining_splits_dir} 中未找到CSV文件")
        return
    
    # 读取metadata.json，获取y_word_dict
    metadata_path = dataset_dir / "processed" / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"未找到元数据文件: {metadata_path}")
    
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    y_word_dict = metadata.get("y_word_dict", {})
    # 获取事件列表（按y_word_dict的顺序）
    event_list = list(y_word_dict.keys())
    
    # 处理每个文件
    for csv_file in csv_files:
        print(f"\n处理文件: {csv_file.name}")
        
        # 读取CSV文件，提取Case id范围
        try:
            df_mining = pd.read_csv(csv_file)
            case_ids = set(df_mining["Case id"].unique())
            print(f"  找到 {len(case_ids)} 个唯一的Case id")
        except Exception as e:
            print(f"  错误: 读取文件失败 - {e}")
            continue
        
        # 调用count_adjacent_relations函数，传入Case id过滤
        try:
            relations = count_adjacent_relations(dataset_name, case_ids_filter=case_ids)
            print(f"  统计到 {len(relations)} 种不同的紧邻关系")
        except Exception as e:
            print(f"  错误: 统计紧邻关系失败 - {e}")
            continue
        
        # 自动调整参数（如果需要）
        if auto_adjust:
            auto_threshold, auto_beta = auto_adjust_parameters(relations, event_list)
            threshold = auto_threshold
            beta = auto_beta
        elif threshold is None:
            threshold = 0.0
        elif beta is None:
            beta = 1
        
        # 计算依赖性分数D和频率矩阵F
        try:
            D, F = calculate_dependency_scores(relations, event_list, beta)
            #print("D:\n",D)
            print(f"  计算依赖性分数矩阵完成 (形状: {D.shape})")
        except Exception as e:
            print(f"  错误: 计算依赖性分数失败 - {e}")
            continue
        
        # 构造概率转移矩阵A
        try:
            A = construct_probability_transition_matrix(D, F, threshold=threshold, epsilon=epsilon)
            print(f"  构造概率转移矩阵完成 (形状: {A.shape})")
        except Exception as e:
            print(f"  错误: 构造概率转移矩阵失败 - {e}")
            continue

        event_to_idx = {event: idx for idx, event in enumerate(event_list)}
        # 将矩阵D转换为DataFrame，包含src, dst, Intensity字段
        result_rows_D = []
        for (src, dst), _ in relations.items():
            if src in event_to_idx and dst in event_to_idx:
                i = event_to_idx[src]
                j = event_to_idx[dst]
                intensity = D[i, j]
                
                if intensity > 0:
                    result_rows_D.append({
                        "src": src,
                        "dst": dst,
                        "Intensity": intensity
                    })
        D_df = pd.DataFrame(result_rows_D)    
        D_df = D_df.sort_values("Intensity", ascending=False)        
        # 将矩阵A转换为DataFrame，包含src, dst, Intensity字段
        result_rows = []
        for (src, dst), _ in relations.items():
            if src in event_to_idx and dst in event_to_idx:
                i = event_to_idx[src]
                j = event_to_idx[dst]
                intensity = A[i, j]
                
                # 只保存强度大于0的关系
                if intensity > 0:
                    result_rows.append({
                        "src": src,
                        "dst": dst,
                        "Intensity": intensity
                    })
        
        result_df = pd.DataFrame(result_rows)
        
        # 按Intensity降序排序
        result_df = result_df.sort_values("Intensity", ascending=False)
        
        # 生成输出文件名（基于输入文件名）
        output_filename = csv_file.stem + ".csv"
        output_path = graph_dir / output_filename
        
        # 保存为CSV文件
        result_df.to_csv(output_path, index=False)
        print(f"  已保存结果到: {output_path}")
        print(f"  共 {len(result_df)} 条紧邻关系记录（强度>0）")
        
        output_filename_D = csv_file.stem + ".csv"
        output_path_D = D_dir / output_filename_D
        D_df.to_csv(output_path_D,index=False)



def process_mining_splits2(dataset_name: str) -> None:
    """
    处理mining_splits文件夹中的每个文件，统计紧邻关系并保存为CSV
    
    参数:
        dataset_name: 数据集名称
    """
    dataset_dir = Path("data/datasets") / dataset_name
    mining_splits_dir = dataset_dir / "mining_splits"
    graph_dir = dataset_dir/ "event_relation_graph"
    graph_dir.mkdir(parents=True, exist_ok=True) 
    
    # 检查mining_splits文件夹是否存在
    if not mining_splits_dir.is_dir():
        raise FileNotFoundError(f"未找到mining_splits文件夹: {mining_splits_dir}")
    
    # 获取所有CSV文件
    csv_files = list(mining_splits_dir.glob("*.csv"))
    
    if not csv_files:
        print(f"警告: 在 {mining_splits_dir} 中未找到CSV文件")
        return
    
    # 读取metadata.json，获取y_word_dict
    metadata_path = dataset_dir / "processed" / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"未找到元数据文件: {metadata_path}")
    
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    y_word_dict = metadata.get("y_word_dict", {})
    
    # 处理每个文件
    for csv_file in csv_files:
        print(f"\n处理文件: {csv_file.name}")
        
        # 读取CSV文件，提取Case id范围
        try:
            df_mining = pd.read_csv(csv_file)
            case_ids = set(df_mining["Case id"].unique())
            print(f"  找到 {len(case_ids)} 个唯一的Case id")
        except Exception as e:
            print(f"  错误: 读取文件失败 - {e}")
            continue
        
        # 调用count_adjacent_relations函数，传入Case id过滤
        try:
            relations = count_adjacent_relations(dataset_name, case_ids_filter=case_ids)
            print(f"  统计到 {len(relations)} 种不同的紧邻关系")
        except Exception as e:
            print(f"  错误: 统计紧邻关系失败 - {e}")
            continue
        
        # 将结果转换为DataFrame，包含src, dst, Intensity字段
        result_rows = []
        for (src, dst), intensity in relations.items():
            result_rows.append({
                "src": src,
                "dst": dst,
                "Intensity": intensity
            })
        
        result_df = pd.DataFrame(result_rows)
        
        # 按Intensity降序排序
        result_df = result_df.sort_values("Intensity", ascending=False)
        
        # 生成输出文件名（基于输入文件名）
        output_filename = csv_file.stem + ".csv"
        output_path = graph_dir / output_filename
        
        # 保存为CSV文件
        result_df.to_csv(output_path, index=False)
        print(f"  已保存结果到: {output_path}")
        print(f"  共 {len(result_df)} 条紧邻关系记录")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=str, help="dataset name")
    parser.add_argument("--mode", type=str, default="splits", 
                       choices=["all", "splits"], 
                       help="处理模式: 'all' 统计所有数据, 'splits' 处理mining_splits文件夹, 生成事件关系图")
    parser.add_argument("--threshold", type=float, default=None, 
                       help="依赖性分数阈值τ，默认None（自动调整）")
    parser.add_argument("--epsilon", type=float, default=1e-8, 
                       help="防止除零的小常数ε，默认1e-8")
    parser.add_argument("--beta", type=int, default=None,
                       help="beta参数，默认None（自动调整）")
    parser.add_argument("--no-auto-adjust", action="store_true",
                       help="禁用自动调整参数")
    args = parser.parse_args()

    if args.mode == "all":
        count_adjacent_relations(args.dataset)
        print_adjacent_relations(args.dataset)
    elif args.mode == "splits":
        process_mining_splits(
            args.dataset, 
            threshold=args.threshold, 
            epsilon=args.epsilon,
            beta=args.beta,
            auto_adjust=not args.no_auto_adjust
        )
        #process_mining_splits2(args.dataset)

if __name__ == "__main__":
    main()