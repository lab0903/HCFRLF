import argparse
from pathlib import Path
import json
import ast
import pandas as pd
import numpy as np

# 生成事件日志、前缀及标签
def split_dataset(dataset_name: str) -> None:
    """
    从 ./datasets/{dataset_name}/{dataset_name}.csv 读取数据，
    按原始顺序切成 5 等份（尽量均匀），保存到 ./datasets/{dataset_name}/processed。
    """
    dataset_dir = Path("data/datasets") / dataset_name
    src_csv = dataset_dir / f"{dataset_name}.csv"
    if not src_csv.is_file():
        raise FileNotFoundError(f"未找到数据集文件: {src_csv}")

    df = pd.read_csv(src_csv)
    # 按Case_id分组，将相同Case_id的Activity聚合在一起
    # 保持原始顺序（如果有时间戳可以按时间排序）
    grouped = df.groupby("Case id", sort=False)["Activity"].apply(list).reset_index()
    grouped.columns = ["Case id", "Activity"]
    grouped["Activity"] = grouped["Activity"].apply(
    lambda lst: [activity.replace(" ", "_") for activity in lst])
    grouped["sequence"] = grouped["Activity"]    

    out_dir = dataset_dir / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    # 生成事件日志
    event_log = grouped[["Case id", "sequence"]]
    event_log.to_csv(out_dir / "event_log.csv", index=False)
    print(f"Saved: {out_dir / 'event_log.csv'} ({len(event_log)} rows)")

    # 按原始顺序切分
    group_prefix = grouped[["Case id", "Activity"]]
    splits = np.array_split(group_prefix, 5)

    for i, part_df in enumerate(splits, start=1):
        # 生成前缀及标签
        result_rows = []
        
        for _, row in part_df.iterrows():
            case_id = row["Case id"]
            # 解析Activity列表（从字符串转为列表）
            activity_str = row["Activity"]
            if isinstance(activity_str, str):
                # 使用ast.literal_eval安全解析字符串列表
                import ast
                activities = ast.literal_eval(activity_str)
            else:
                activities = activity_str
            
            # 为每个前缀位置生成一行（排除最后一个activity，因为它没有next_act）
            for k in range(1, len(activities)):
                prefix = " ".join(activities[:k])  # 前缀：前k个activity用空格连接
                next_act = activities[k]  # 下一个activity
                result_rows.append({
                    "Case id": case_id,
                    "prefix": prefix,
                    "k": k,
                    "next_act": next_act
                })
        
        # 转换为新的DataFrame
        result_df = pd.DataFrame(result_rows)

        train_test = out_dir/ "train_test"
        train_test.mkdir(parents=True, exist_ok=True) 
        
        out_path = train_test / f"part_{i}.csv"
        result_df.to_csv(out_path, index=False)
        print(f"Saved: {out_path} ({len(result_df)} rows)")

# 将原始日志拆分成两份（比例为4:1），用于挖掘过程模型
def split_mining_model(dataset_name: str) -> None:
    dataset_dir = Path("data/datasets") / dataset_name
    src_csv = dataset_dir / f"{dataset_name}.csv"
    if not src_csv.is_file():
        raise FileNotFoundError(f"未找到数据集文件: {src_csv}")

    df = pd.read_csv(src_csv)
    # 读取已有的5个部分，获取case id范围
    part_files = [dataset_dir / f"processed/train_test/part_{i}.csv" for i in range(1, 6)]
    part_dfs = []
    part_case_ids = []
    # 加载每个部分的数据
    for part_file in part_files:
        if not part_file.is_file():
            raise FileNotFoundError(f"未找到部分文件: {part_file}")
        
        part_df = pd.read_csv(part_file)
        part_dfs.append(part_df)
        # 获取这个部分的case id列表
        part_case_ids.append(set(part_df['Case id'].unique()))
    
    # 按原始顺序分组，并将Activity中的空格替换为下划线
    df["Activity"] = df["Activity"].str.replace(" ", "_")
    
    # 定义需要的组合
    combinations = [
        ("part_2_5", [1, 2, 3, 4]),  # 注意：part编号是1-based，索引是0-based
        ("part_1_part_3_5", [0, 2, 3, 4]),
        ("part_1_2_part_4_5", [0, 1, 3, 4]),
        ("part_1_3_part_5", [0, 1, 2, 4]),
        ("part_1_4", [0, 1, 2, 3])
    ]
    
    # 为每个组合创建数据集
    for combo_name, part_indices in combinations:
        # 合并指定部分的case id5
        selected_case_ids = set()
        for idx in part_indices:
            selected_case_ids.update(part_case_ids[idx])
        
        # 从原始数据中筛选对应的行
        combo_df = df[df['Case id'].isin(selected_case_ids)].copy()
        mining_splits_dir = dataset_dir / "mining_splits"
        mining_splits_dir.mkdir(parents=True, exist_ok=True) 
        # 保存为CSV文件
        output_path = dataset_dir / f"mining_splits/{combo_name}.csv"
        combo_df.to_csv(output_path, index=False)
        print(f"已保存: {output_path.name} (共{len(combo_df)}行, {len(selected_case_ids)}个Case)")
    
    print("\n所有组合数据集已保存完成！")

# 生成事件字典
def extract_logs_metadata(dataset_name: str) -> None:
    dataset_dir = Path("data/datasets") / dataset_name
    src_csv = dataset_dir / f"{dataset_name}.csv"
    if not src_csv.is_file():
        raise FileNotFoundError(f"未找到数据集文件: {src_csv}")

    df = pd.read_csv(src_csv)

    keys = ["[PAD]", "[UNK]", "[SOS]"]
    df["Activity"] = df["Activity"].str.replace(" ", "_")
    activities = list(df["Activity"].unique())
    keys.extend(activities)
    val = range(len(keys))

    coded_activity = dict({"x_word_dict": dict(zip(keys, val))})
    coded_activity_normal = dict({"y_word_dict": dict(zip(activities, range(len(activities))))})

    coded_activity.update(coded_activity_normal)
    coded_json = json.dumps(coded_activity, indent=4)
    with open(f"{dataset_dir}/processed/metadata.json", "w") as metadata_file:
        metadata_file.write(coded_json)

# 返回序列最大长度
def get_max_sequence_length(dataset_name: str) -> int:
    """
    读取 event_log.csv，返回 sequence 字段中最长序列的事件数。
    序列存储为列表的字符串表示，例如 "['A', 'B', 'C']"。
    """
    event_log_dir = Path("data/datasets") / dataset_name / ("processed/event_log.csv")
    df = pd.read_csv(event_log_dir)
    if "sequence" not in df.columns:
        raise ValueError("缺少 sequence 列")

    def seq_len(seq_str):
        # 将字符串安全解析为列表
        seq = ast.literal_eval(seq_str) if isinstance(seq_str, str) else seq_str
        if not isinstance(seq, (list, tuple)):
            raise ValueError(f"sequence 列存在非序列数据: {seq_str}")
        return len(seq)

    return df["sequence"].apply(seq_len).max()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=str, help="dataset name")
    args = parser.parse_args()

    split_dataset(args.dataset)
    split_mining_model(args.dataset)
    extract_logs_metadata(args.dataset)
    len = get_max_sequence_length(args.dataset)
    print("len: ", len)


if __name__ == "__main__":
    main()