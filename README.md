# ownRec
基于 MiniOneRec 的生成式推荐流程，将商品文本编码为连续向量，并用残差 K-Means 构造多级语义标识符 SID。针对 TS-Rec 指出的 SID token 随机初始化和细粒度语义对齐不足问题，我设计了一个适合 Colab 的低资源版本：不调用教师大模型，而是从每个 SID token 对应的商品簇中使用 TF-IDF 提取关键词，并用这些关键词在预训练语言模型中的 embedding 均值初始化 SID token。同时构造语义到 SID、SID 到语义的双向辅助任务，通过消融实验分析语义初始化和 token 级对齐对 HR、NDCG 的影响
