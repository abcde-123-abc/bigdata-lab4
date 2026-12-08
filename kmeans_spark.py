from pyspark.sql import SparkSession
from pyspark.ml.clustering import KMeans
from pyspark.ml.feature import VectorAssembler

# 创建Spark会话，local[*]本地多线程模拟并行计算
spark = SparkSession.builder \
    .appName("ParallelKMeans") \
    .master("local[*]") \
    .getOrCreate()

# 读取HDFS上的CSV数据集
data_df = spark.read.csv(
    "hdfs://localhost:9000/user/hadoop/lab4/input/data.csv",
    header=False,
    schema="x double, y double"
)

# 将特征列合并为MLlib要求的向量格式
assembler = VectorAssembler(inputCols=["x", "y"], outputCol="features")
data_vec = assembler.transform(data_df)

# K-Means参数与单机版完全一致：k=3，相同随机种子
k = 3
kmeans = KMeans(k=k, seed=0)
model = kmeans.fit(data_vec)

# 输出聚类中心
centers = model.clusterCenters()
print("=" * 50)
print("===== Spark并行版 K-Means 运行结果 =====")
print("=" * 50)
print("聚类中心坐标：")
for i, center in enumerate(centers):
    print(f"  簇{i}：x = {center[0]:.6f}, y = {center[1]:.6f}")

# 预测样本标签
predictions = model.transform(data_vec)
print("\n前10条样本的聚类标签：")
predictions.select("prediction").show(10, truncate=False)

# 保存聚类中心到本地
with open("spark_centers.csv", "w") as f:
    for center in centers:
        f.write(f"{center[0]:.6f},{center[1]:.6f}\n")

# 保存样本标签到HDFS
predictions.select("prediction").write.mode("overwrite").csv(
    "hdfs://localhost:9000/user/hadoop/lab4/output/spark_labels"
)

print("\n聚类中心已保存到 spark_centers.csv")
print("样本标签已保存到HDFS路径：/user/hadoop/lab4/output/spark_labels")

spark.stop()

