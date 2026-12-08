import numpy as np
from sklearn.cluster import KMeans

# 读取本地数据集
data = np.loadtxt("data.csv", delimiter=",")

# K-Means参数：k=3，固定随机种子保证结果可复现
k = 3
kmeans = KMeans(n_clusters=k, random_state=0, n_init=10)
kmeans.fit(data)

# 打印结果
print("=" * 50)
print("===== 单机非并行版 K-Means 运行结果 =====")
print("=" * 50)
print("聚类中心坐标：")
for i, center in enumerate(kmeans.cluster_centers_):
    print(f"  簇{i}：x = {center[0]:.6f}, y = {center[1]:.6f}")

print("\n前10条样本的聚类标签：")
print(kmeans.labels_[:10])

# 保存结果文件
np.savetxt("single_centers.csv", kmeans.cluster_centers_, delimiter=",", fmt="%.6f")
np.savetxt("single_labels.csv", kmeans.labels_, fmt="%d")
print("\n结果已保存：single_centers.csv（聚类中心）、single_labels.csv（样本标签）")

