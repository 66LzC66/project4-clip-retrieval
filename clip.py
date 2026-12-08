import json
import math
from pathlib import Path
import numpy as np
from preprocess_image import PreprocessImage
from preprocess_text import PreprocessText
from image_encoder import ImageEncoder
from text_encoder import TextEncoder


class CLIP:
    def __init__(self, path=None):
        """Provided: Load only the fine-tuned OpenCLIP parameters and original BPE."""
        if path is None:
            path = Path(__file__).resolve().parent / 'openclip.npz'
        self.weights = {}
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata']))
            merges = data['bpe_merges'].tolist()
            for key in data.files:
                if key not in ('metadata', 'format_version', 'bpe_merges'):
                    self.weights[key] = data[key]
        self.preprocess_image = PreprocessImage()
        self.preprocess_text = PreprocessText(merges)
        self.image_encoder = ImageEncoder(self.weights)
        self.text_encoder = TextEncoder(self.weights)

    def encode_image(self, path):
        return self.image_encoder(self.preprocess_image(path))

    def encode_text(self, text):
        return self.text_encoder(self.preprocess_text(text))

    def similarity(self, images, texts):
        """TODO-08: Compare normalized image/text vectors; return [N,M].
        给 N 张图 [N,512] 和 M 条文本 [M,512] 的单位向量，算出它们两两之间的余弦相似度，得到一个 [N,M] 的分数矩阵。"""
        # Step 1: Transpose text vectors; [M,512] -> [512,M]. (provided)
        transposed = texts.T

        # Step 2: Multiply images [N,512] by texts [512,M] to obtain cosine scores. [TODO-08]
        # 两塔输出均为单位向量，点积即余弦相似度：方向越一致，匹配得分越高。
        return images @ transposed  # [N,M],每一个元素[i,j]对应 图i 和 文j 的相似度(0~1)

    def contrastive_loss(self, images, texts):
        """TODO-09: Average image-to-text/text-to-image cross-entropy for B pairs.
        同一个 [B,B] 相似度矩阵，正向过一遍（图→文），转置后再过一遍（文→图），两个方向各算一份交叉熵，最后平均
        跟similarity不同的是contrastive_loss是用损失把向量训练到对齐,而similarity是用已经对齐的向量做推理是否相似"""
        # Step 1: Compute paired-batch cosine similarities; [B,B]. [TODO-09]
        # B 张图与 B 条文本两两配对；正确配对只在主对角线：第 i 张图配第 i 条文本。
        cosine = images @ texts.T  # [B,B] (中间变量)

        # Step 2: Exponentiate the learned inverse-temperature parameter. (provided) Step2~3用来放大softmax输入
        #温度 τ 必须大于 0，但神经网络参数可以取负、取零，如果直接优化 τ，可能优化到 0 或负数，softmax 就崩了
        #所以要让网络学 log(1/τ)，用的时候再 exp
        #weights["logit_scale"]是权重里的一个可学习标量，训练时和两个塔一起被优化，存的是对数值
        scale = np.exp(self.weights['logit_scale'])

        # Step 3: Multiply cosine scores by this scale to obtain logits; [B,B]. [TODO-09]
        #logit_scale 是可学习的"温度倒数"1/τ：高温 → 分布平 低温 → 分布尖放大
        #softmax 对输入尺度非常敏感，输入太小模型判断不自信，这是乘scale的原因
        #1.logits = cosine = [0.8, 0.1, -0.2]           | 2.logits = cosine*scale = [80, 10, -20]
        #  softmax:                                     |   softmax:
        #  exp(0.8)=2.23, exp(0.1)=1.11, exp(-0.2)=0.82 |   exp(80) 巨大，exp(10)、exp(-20) 相对可忽略
        #  和 = 4.16                                    |
        #  概率 = [0.54, 0.27, 0.20]                    |   概率 ≈ [1.0, 0.0, 0.0]
        logits = cosine * scale  # [B,B]

        # Step 4: Process both retrieval directions (loop scaffold provided).
        # For either direction, row i's correct candidate is column i.
        losses = []
        #同一个 [B,B] 相似度矩阵，正向过一遍（图→文），转置后再过一遍（文→图），两个方向各算一份交叉熵，最后平均
        for direction in (logits, logits.T): #图→文 固定一张图，在所有文本里找最匹配的 #文→图 固定一段文，在所有图里找最匹配的
            # Step 5: Subtract each row's maximum for numerical stability. (provided)  
            #keepdims=True归约后不要把被消掉的那一维删掉，而是保留成长度1，否则影响shifted广播
            row_max = direction.max(axis=1, keepdims=True)
            shifted = direction - row_max #防止下一步 exp 溢出

            # Step 6: Exponentiate, then sum over candidates in each row; [B]. [TODO-09]
            #已减行最大值（Step 5），exp 不会溢出，不会inf；行和即 softmax 的分母（配分函数）。
            exp_shifted = np.exp(shifted)      # [B,B]
            row_sums = exp_shifted.sum(axis=1)  # [B]

            # Step 7: Use standard-library log(sum) minus the correct-pair logit. [TODO-09]
            # -log(p_correct) = log(sum(exp(shifted))) - shifted[i,i].
            # log-sum-exp 形式，数值稳定；用标准库 math.log 逐行处理标量。
            row_losses = []
            #把direction[B,B]转换成元组(B,B)之后取第一个B，如果direction=logits，固定行取各列的相似度，遍历行，direction=logits.T同理
            for i in range(direction.shape[0]): 
                #如果direction=logits，求和固定的这一行的所有列的相似度，再减去正确类的分数，因为第i个样本的正确候选就是第i列
                row_losses.append(math.log(float(row_sums[i])) - float(shifted[i, i])) #正确类的负对数概率，即交叉熵损失

            # Step 8: Average row losses for this retrieval direction. [TODO-09]
            # 该方向（图→文 或 文→图）的批量平均交叉熵。一个解释性的指标，当损失函数，驱动两个塔把图文对齐。
            losses.append(sum(row_losses) / len(row_losses))

        # Step 9: Average the two directions and return a Python scalar. [TODO-09]
        # 对称目标：图→文与文→图两个方向取平均，保证双向检索都被训练；返回 Python float。
        return (losses[0] + losses[1]) / 2.0

    def rank(self, scores):
        """Provided: Rank candidates using Python's stable basic list sorting.
        给一组分数排序，返回“从高到低”的候选索引"""
        # Step 1: Create candidate indices using the standard range/list functions.
        order = list(range(len(scores))) #[0, 1, 2, …, N-1]

        # Step 2: Sort indices by descending score; stable ties keep original order.
        #lambda定义匿名函数，输入index返回-score[index]，然后sort根据lambda的返回值排序(降序)
        order.sort(key=lambda index: -float(scores[index])) 

        # Step 3: Return integer indices; order[:5] gives Top-5.
        return np.array(order, dtype='int64')
