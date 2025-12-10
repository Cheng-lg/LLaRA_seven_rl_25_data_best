import numpy as np

# 读取生成的码本
codes = np.load('./data/ref/movielens/item_codes.npy')

print("Codes shape:", codes.shape) # 应该是 (1683, 3)
print("前 5 个物品的 Codes:\n", codes[:5])
print("Codes 的最大值:", codes.max()) # 不应该超过 255
print("Codes 的最小值:", codes.min()) # 应该是 0
