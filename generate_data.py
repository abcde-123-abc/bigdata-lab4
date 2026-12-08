import numpy as np

# 固定随机种子，保证每次生成数据完全一致
np.random.seed(0)
# 生成3个簇的二维数据，每簇50个样本
cluster1 = np.random.normal([2, 2], 0.5, (50, 2))
cluster2 = np.random.normal([7, 8], 0.6, (50, 2))
cluster3 = np.random.normal([10, 2], 0.5, (50, 2))

data = np.vstack([cluster1, cluster2, cluster3])
# 保存为csv，两列数值
np.savetxt("data.csv", data, delimiter=",", fmt="%.6f")
print("数据集生成完成：150条二维样本，3个簇，保存为 data.csv")

