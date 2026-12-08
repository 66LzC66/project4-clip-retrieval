import numpy as np
from image_encoder import LayerNorm, TransformerBlock


class TextEncoder:
    def __init__(self, weights):
        self.embedding = weights['token_embedding.weight'] # [49408,512]
        self.position = weights['positional_embedding']    # [77,512]
        self.blocks = []
        for layer in range(12):
            prefix = 'transformer.resblocks.' + str(layer) #拼出这一层在权重字典里的前缀，例如 transformer.resblocks.0、transformer.resblocks.1 … transformer.resblocks.11
            #用这个前缀从 weights 里取出该层的参数，构造一个 TransformerBlock，8 是注意力头数
            self.blocks.append(TransformerBlock(weights, prefix, 8)) #12层 宽度 512=8*64、8 个头、头维 64
        
        self.post_norm = LayerNorm(weights['ln_final.weight'], weights['ln_final.bias'])
        self.projection = weights['text_projection']       # [512,512],可学习的投影矩阵,一个共享图文空间

    def embed(self, tokens):
        """Provided: Look up word vectors and add the learned positions."""

        #token(77,)是分词器对文本编码得到的id数组 tokens是多个token组合成batch
        #token = [49406, 320, 1125, 539, 320, 2368, 49407, 0, 0, …, 0]
        #           SOT |            正文            |EOT   |PAD…………
        #长度 = 77
        
        # Step 1: Gather one 512-feature vector per token; [B,77,512].
        
        #embedding[49408,512]是每个id(词)的512维稠密向量表示的表格
                  #列 0    列 1    列 2   …   列 511
        #行 0    [ 0.012  -0.034   0.087  …  -0.021 ]   ← id=0    的 token 向量
        #行 1    [-0.005   0.041  -0.002  …   0.033 ]   ← id=1    的 token 向量
        #......
        #用整数数组去索引另一个数组，tokens是索引数组，[B,77] 保留，被索引的“行”扩展成 512 维
        words = self.embedding[tokens] #[B,77,512]

        # Step 2: Add positions by broadcasting over the batch axis.
        #words是位置无关的，他的512维只编码“是哪个词”，不编码“排第几”，如“狗 咬 人”和“人 咬 狗”解析出来的words是一样的，需要加上位置编码
        return words + self.position #[77,512] 可学习的位置编码

    def __call__(self, tokens):
        """TODO-07: Pool the EOT text token and return unit vectors; [B,512]."""
        # Step 1: Look up word vectors and add positions; [B,77,512]. (provided)
        x = self.embed(tokens)

        # Step 2: Run all 12 Transformer layers, hiding future tokens. [TODO-07]
        # This actual OpenCLIP tower uses causal attention without a padding mask.
        #x只包含“这个 token 本身是谁”，不包含“它和周围词的关系”
        #bank在river bank里是河岸；在bank account里是银行 embed后这两个句子中bank的向量一模一样，模型此时还不知道这个词在句子里到底啥意思
        #把token(77,)中77个向量,反复“互相交流”12轮,每一轮（每个 block）里,每个格会去看它前面的格,把前面格子的信息吸收一点进来
        for block in self.blocks:
            x = block(x, causal=True) #causal=True类似从左到右读句子,每个格子吸收一点前面格子的信息

        # Step 3: Apply feature normalization to all output tokens; [B,77,512]. (provided)
        #12层的Transformer中每一次都有残差相加，某些维度的数值可能变得很大或很小
        #后面做投影 pooled @ projection，数值太大会相似度失真，数值太小会区分度消失
        #LayerNorm()归一化：把 [B,77,512] 里每个 token 的 512 维向量，各自“拉回”到均值 0、标准差 1 附近，让数值稳定、尺度一致
        x = self.post_norm(x)

        # Step 4: Locate the first EOT=49407 token for each sample; [B]. [TODO-07]
        # EOT is the largest token ID; a basic loop also handles EOT inside user text.
        #tokens==49407得到一个布尔数组，只有EOT的位置是True
        #.argmax是返回数组第一个最大元素下标，就是第一个EOT的下标
        eot_positions = (tokens == 49407).argmax(axis=1) #[B] B句话中句号的位置的数组
        #注意：当某行完全没有EOT时会返回0，但是encode上游保证了每行末尾一定是49407(preprocess_text.py)

        # Step 5: Slice one EOT vector per sample, then stack; [B,512]. [TODO-07]
        #最后需要一句话 → 一个向量：TextEncoder 要输出的不是 77 个向量，而是每个样本一个 512 维向量，需要池化成512维的向量
        #池化：最能代表一句话的是 起始点SOT和句号EOT，而EOT经过12层Transformer有前面单词的信息，拿他代表一句话最合适
        #找到x里面每个batch的EOT的512维度的向量
        #行号数组:      [0,    1,    2,   …, B-1] ←np.arange(tokens.shape[0])
        #EOT 位置数组:  [6,    3,    6,   …, 4  ] ←eot_positions
        #               ↓     ↓     ↓         ↓
        #取:          x[0,6] x[1,3] x[2,6] … x[B-1,4]
        pooled = x[np.arange(tokens.shape[0]), eot_positions] #[B,512] 

        # Step 6: Project pooled vectors into the shared space; [B,512]. [TODO-07]
        # text_projection is [in,out]; do NOT transpose it.
        #与图像塔 visual.proj 一样：把文本特征投到 512 维共享图文空间(self.projection)，单位化处理后供余弦相似度比较(记得单位化Step7~9)。
        output = pooled @ self.projection  # [B,512]

        # Step 7: Sum squared features, then take sqrt for row lengths; [B,1]. (provided)
        #计算output模长
        squared = output * output
        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))

        # Step 8: Clamp lengths below 1e-12 with boolean indexing. (provided)
        #防除零保护，把实在接近0的数改为1e-12
        lengths[lengths < 1e-12] = 1e-12

        # Step 9: Divide each vector by its length using broadcasting; [B,512]. (provided)
        #相似度=a · b=‖a‖ · ‖b‖ · cos(θ) 要使相似度的判断只与角度有关，得先把a、b标准化(单位化)
        return output / lengths
