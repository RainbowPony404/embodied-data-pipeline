import pandas as pd

# 1. 读取批量解析后的 1941 帧超级大表
df = pd.read_csv("multi_robot_data.csv")
print(f"📊 体检开始，当前大表共有 {len(df)} 帧数据。\n")

# ==========================================
# 步骤一：全局扫描，找出“最差的关节”
# ==========================================
# 我们不写死关节，而是动态生成所有关节的名字
joint_list = [f"Q{i}" for i in range(48)]

error_records = []

for joint in joint_list:
    # 动态拼接列名
    desired_col = f"Desired_{joint}"
    current_col = f"Current_{joint}"
    
    # 如果表里有这个关节，就计算它的 MAE（平均绝对误差）
    if desired_col in df.columns and current_col in df.columns:
        mae = (df[desired_col] - df[current_col]).abs().mean()
        error_records.append({"Joint": joint, "MAE": mae})

# 把结果转成小表，按误差降序排列
joint_errors_df = pd.DataFrame(error_records).sort_values(by="MAE", ascending=False)

print("🏆 最容易出问题的关节 Top 3：")
print(joint_errors_df.head(3).to_string(index=False))
print("-" * 40)

# 拿到排名第一的罪魁祸首
worst_joint = joint_errors_df.iloc[0]["Joint"]
print(f"🔍 系统自动锁定：最差关节是 {worst_joint}\n")


# ==========================================
# 步骤二：按文件聚合，找出“最烂的包”
# ==========================================
desired_col = f"Desired_{worst_joint}"
current_col = f"Current_{worst_joint}"

# 算这一列的误差
df["Worst_Error"] = (df[desired_col] - df[current_col]).abs()

# 按文件分组，求平均误差，降序排列
file_rank = df.groupby("Source_File")["Worst_Error"].mean().sort_values(ascending=False)

print("📦 各数据包的 {worst_joint} 误差排行榜：")
print(file_rank)
print("-" * 40)

# 拿到最烂的文件
worst_file = file_rank.index[0]
print(f"🚨 最烂的数据包是: {worst_file}\n")


# ==========================================
# 步骤三：帧级下钻，抓出案发现场
# ==========================================
# 过滤出那个最烂的包
worst_df = df[df["Source_File"] == worst_file]

# 按误差降序排，取前 3 帧
top_bad_frames = worst_df.sort_values(by="Worst_Error", ascending=False).head(3)

print(f"💀 {worst_file} 中最糟糕的 3 帧案发现场：")
print(top_bad_frames[["Timestamp", "Worst_Error"]].to_string(index=False))
