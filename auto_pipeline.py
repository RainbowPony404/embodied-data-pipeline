import argparse
import os
import cv2
import json
import base64
import pandas as pd
import matplotlib.pyplot as plt
from mcap.reader import make_reader

def parse_mcap(folder):
    """解析文件夹里所有 .mcap，返回图像表和关节表"""
    image_list = []
    joint_list = []

    for filename in os.listdir(folder):
        if not filename.endswith(".mcap"):
            continue
        filepath = os.path.join(folder, filename)
        print(f"  正在解析: {filename}")

        try:
            with open(filepath, "rb") as f:
                reader = make_reader(f)
                for schema, channel, message in reader.iter_messages():
                    if channel.topic != "/whole_body/frame":
                        continue

                    data = json.loads(message.data.decode("utf-8"))
                    ts = data["sample_time_ns"]

                    # 图像
                    b64 = data["colors"]["color_0"]["data"]
                    os.makedirs("images", exist_ok=True)
                    img_path = os.path.join("images", f"{ts}.jpg")
                    with open(img_path, "wb") as img:
                        img.write(base64.b64decode(b64))
                    image_list.append({"image_timestamp": ts, "image_path": img_path})

                    # 关节
                    q_cur = data["states"]["robot_q_current"]
                    hand_state = data["states"]["hand_state"]
                    q_des = data["actions"]["robot_q_desired"]
                    hand_cmd = data["actions"]["hand_cmd"]
                    full_state = q_cur + hand_state
                    full_action = q_des + hand_cmd

                    row = {"joint_timestamp": ts, "Source_File": filename}
                    for i in range(len(full_state)):
                        row[f"Current_Q{i}"] = round(full_state[i], 4)
                    for i in range(len(full_action)):
                        row[f"Desired_Q{i}"] = round(full_action[i], 4)
                    joint_list.append(row)
        except Exception as e:
            print(f"  ❌ {filename} 解析失败: {e}")

    return pd.DataFrame(image_list), pd.DataFrame(joint_list)


def align_data(image_df, joint_df, tolerance=20_000_000):
    """用 merge_asof 对齐图像和关节"""
    image_df = image_df.sort_values("image_timestamp")
    joint_df = joint_df.sort_values("joint_timestamp")
    aligned = pd.merge_asof(
        image_df, joint_df,
        left_on="image_timestamp",
        right_on="joint_timestamp",
        direction="nearest",
        tolerance=tolerance,
    )
    return aligned

def drop_invalid_frames(df, max_gap=100_000_000):
    """删掉未匹配的 NaN 行 + 时间戳断层"""
    # 1. 删掉对齐后未匹配的行（joint_timestamp 是 NaN）
    df = df.dropna(subset=["joint_timestamp"]).reset_index(drop=True)

    # 2. 按时间排序
    df = df.sort_values("joint_timestamp").reset_index(drop=True)

    # 3. 断层检测
    gap = df["joint_timestamp"].diff()
    invalid = gap > max_gap
    print(f"发现 {invalid.sum()} 个断层点")

    # 4. 丢掉断层行
    return df[~invalid].reset_index(drop=True)

def drop_blurry_frames(df, blur_threshold=300):
    """删掉清晰度低于阈值的帧"""
    keep = []
    for _, row in df.iterrows():
        img = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        score = cv2.Laplacian(img, cv2.CV_64F).var()
        if score >= blur_threshold:
            keep.append(row)
    return pd.DataFrame(keep).reset_index(drop=True)

def audit_data(df):
    """动态找最差关节、最差文件、最差帧"""
    joint_cols = [c for c in df.columns if c.startswith("Current_Q")]
    joint_list = [c.replace("Current_", "") for c in joint_cols]

    records = []
    for joint in joint_list:
        cur = f"Current_{joint}"
        des = f"Desired_{joint}"
        if cur in df.columns and des in df.columns:
            mae = (df[des] - df[cur]).abs().mean()
            records.append({"Joint": joint, "MAE": mae})

    rank = pd.DataFrame(records).sort_values("MAE", ascending=False)
    worst_joint = rank.iloc[0]["Joint"]
    print(f"\n最差关节: {worst_joint}")

    df["Worst_Error"] = (df[f"Desired_{worst_joint}"] - df[f"Current_{worst_joint}"]).abs()
    file_rank = df.groupby("Source_File")["Worst_Error"].mean().sort_values(ascending=False)
    worst_file = file_rank.index[0]
    print(f"最差文件: {worst_file}")
    print(file_rank.head(3))

    worst_df = df[df["Source_File"] == worst_file]
    top = worst_df.sort_values("Worst_Error", ascending=False).head(3)
    print("\n最差 3 帧:")
    print(top[["joint_timestamp", "Worst_Error"]].to_string(index=False))

    return worst_joint, worst_file

def plot_error(df, worst_joint, output_dir):
    """画最差关节的误差曲线"""
    errors = (df[f"Desired_{worst_joint}"] - df[f"Current_{worst_joint}"]).abs()

    plt.style.use("dark_background")
    plt.figure(figsize=(12, 5))
    plt.plot(errors.values, color="#ff4d4d", linewidth=1)
    plt.axhline(0.15, color="#ffcc00", linestyle="--", label="threshold 0.15")
    plt.title(f"{worst_joint} Tracking Error")
    plt.xlabel("Frame")
    plt.ylabel("Abs Error (rad)")
    plt.legend()
    plt.tight_layout()

    path = os.path.join(output_dir, "error_plot.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"图表已保存: {path}")

def export_jsonl(df, output_dir, threshold=0.15):
    """导出训练集和异常报告"""
    good = df[df["Worst_Error"] <= threshold]
    bad = df[df["Worst_Error"] > threshold]
    # 动态筛出所有 Desired_Q 列，不写死 range(48)
    state_cols = [c for c in df.columns if c.startswith("Current_Q")]
    action_cols = [c for c in df.columns if c.startswith("Desired_Q")]
    # 训练集
    good_path = os.path.join(output_dir, "train.jsonl")
    with open(good_path, "w", encoding="utf-8") as f:
        for _, row in good.iterrows():
            sample = {
                "instruction": "make the bed",
                "image_path": row["image_path"],
                "state": [row[c] for c in state_cols],
                "action": [row[c] for c in action_cols],
            }
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    # 异常报告
    bad_path = os.path.join(output_dir, "bad_report.jsonl")
    with open(bad_path, "w", encoding="utf-8") as f:
        for _, row in bad.iterrows():
            sample = {
                "Timestamp": int(row["joint_timestamp"]),
                "Worst_Error": float(row["Worst_Error"]),
                "Source_File": row["Source_File"],
            }
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"\n训练集 {len(good)} 条 -> {good_path}")
    print(f"异常报告 {len(bad)} 条 -> {bad_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True, help="mcap 文件夹路径")
    parser.add_argument("--output", default="output", help="输出目录")
    parser.add_argument("--threshold", type=float, default=0.15)
    args = parser.parse_args()

    print("1. 解析 mcap...")
    image_df, joint_df = parse_mcap(args.folder)

    print("2. 时间戳对齐...")
    aligned = align_data(image_df, joint_df)
    print(f"   对齐后 {len(aligned)} 行，未匹配 {aligned['joint_timestamp'].isna().sum()} 行")

    aligned = drop_invalid_frames(aligned)
    aligned = drop_blurry_frames(aligned, blur_threshold=300)

    print("3. 自动审计...")
    worst_joint,worst_file = audit_data(aligned)

    print("4.画误差图")
    plot_error(aligned,worst_joint,args.output)

    print("5. 导出 JSONL...")
    os.makedirs(args.output, exist_ok=True)
    export_jsonl(aligned, args.output,args.threshold)


if __name__ == "__main__":
    main()
