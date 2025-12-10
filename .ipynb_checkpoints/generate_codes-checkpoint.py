# 加载sasrec模型，提取item向量，运行rq-kmeans，保存code即索引，保存code对应的向量，即质心权重。
# 保存到data/ref/movielens/item_codes.npy code索引； codebook_weights.pkl索引对应的权重
import torch
import numpy as np
import pickle
import os
import faiss  # 需要 pip install faiss-gpu-cu11
from recommender.A_SASRec_final_bce_llm import SASRec, Caser, GRU # 引入模型定义以防pickle报错
from SASRecModules_ori import *

def generate_rq_codes():
    # 1. 配置路径 确保sasrec的权重
    # 2. rq-kmeans的参数
    # 3. 加载sasrec模型，获取item embedding
    # 4. 训练rq-kmeans
    # 5. 保存文件，code，质心权重
    
    # 1. 配置路径 确保sasrec的权重
    rec_model_path = './rec_model/movielens.pt' 
    save_dir = './data/ref/movielens'
    
    
    # 2. rq-kmeans的参数
    num_codebooks = 3      # 码本层数
    codebook_size = 256    # 码本大小 (8-bit)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Loading SASRec model from {rec_model_path}...") 
    
    
    # 3. 加载sasrec模型，获取item embedding
    rec_model = torch.load(rec_model_path, map_location=device)
    # 获取 Item Embeddings (去掉 padding 0 或者保留看你需求，通常 item_num 包含 padding)
    # SASRec 的 item_embeddings.weight shape 是 [item_num + 1, hidden_size]
    item_emb_matrix = rec_model.item_embeddings.weight.data.cpu().numpy()

    num_items, dim = item_emb_matrix.shape
    print(f"Item Embeddings Shape: {item_emb_matrix.shape}")
    
    # 4. 训练rq-kmeans
    print(f"Start RQ-KMeans Clustering (M={num_codebooks}, K={codebook_size})...")
    
    residual = item_emb_matrix.copy()
    all_codes = np.zeros((num_items, num_codebooks), dtype=np.int32) # code初始化
    all_centroids = [] 

    for i in range(num_codebooks):
        # 每一层执行一次, 一次对所有item都执行
        # 第一层码本, 被所有item 训练出256个质心, 保存所有质心, 找所有物品的第一层code 
        # 计算残差, 用当前残差减去对应code的质心向量,所谓下一层的新的残差
        print(f"Training Codebook {i+1}...")
        # 使用 faiss 训练
        kmeans = faiss.Kmeans(d=dim, k=codebook_size, niter=50, verbose=True, gpu=True)
        kmeans.train(residual)
        
        # 保存这一层的质心
        centroids = kmeans.centroids # [codebook_size, dim]
        all_centroids.append(centroids)
        
        # 搜索最近的质心作为 Code
        D, I = kmeans.index.search(residual, 1)
        all_codes[:, i] = I.squeeze()
        
        # 计算残差：Residual = Current - Centroid
        reconstructed = centroids[I.squeeze()]
        residual = residual - reconstructed
        
    # 5. 保存文件，code，质心权重
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 保存 Code 索引 [num_items, 3] 所有物品的3层码本
    code_path = os.path.join(save_dir, 'item_codes.npy')
    np.save(code_path, all_codes)
    print(f"Item Codes saved to {code_path}")

    # 保存质心权重 List[np.array]  [[第一层码本],[第二层],[第三层]], 每一层大小是256*64 即保存了三层码本的所有质心向量
    weight_path = os.path.join(save_dir, 'codebook_weights.pkl')
    with open(weight_path, 'wb') as f:
        pickle.dump(all_centroids, f)
    print(f"Codebook Weights saved to {weight_path}")

if __name__ == "__main__":
    generate_rq_codes()