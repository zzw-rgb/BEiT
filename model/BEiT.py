import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    """把输入图片切成 patch，并把每个 patch 映射成一个 Transformer token。"""

    def __init__(self, image_size=32, patch_size=4, in_channels=3, embed_dim=192):
        super(PatchEmbed, self).__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")

        # 例如 32x32 图片、patch_size=4 时，会得到 8x8=64 个 patch。
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.patch_dim = in_channels * patch_size * patch_size

        # 用卷积实现 patch embedding：kernel_size 和 stride 都等于 patch_size，
        # 等价于不重叠地切 patch 后，再把每个 patch 投影到 embed_dim 维。
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x):
        # [B, 3, H, W] -> [B, embed_dim, grid, grid]
        x = self.proj(x)

        # [B, embed_dim, grid, grid] -> [B, num_patches, embed_dim]
        # Transformer 需要的是 token 序列，所以把二维 patch 网格展平成一维序列。
        x = x.flatten(2).transpose(1, 2)
        return x


class BEiTEncoder(nn.Module):
    """BEiT 的主干 encoder：PatchEmbed + cls token + mask token + Transformer blocks。"""

    def __init__(
        self,
        image_size=32,
        patch_size=4,
        in_channels=3,
        embed_dim=192,
        depth=6,
        num_heads=3,
        mlp_ratio=4.0,
        dropout=0.0,
    ):
        super(BEiTEncoder, self).__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")

        # patch_embed 负责把图片变成 token 序列，是 ViT/BEiT 的第一步。
        self.patch_embed = PatchEmbed(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
        )
        self.num_patches = self.patch_embed.num_patches
        self.embed_dim = embed_dim

        # cls_token 用于整张图片的全局表征，第二阶段分类时取它作为特征。
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # mask_token 用于替换被遮住的 patch token，让模型根据上下文恢复被遮住的信息。
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # 位置编码让 Transformer 知道每个 patch 来自图片中的哪个位置。
        # 多出来的 1 个位置给 cls_token 使用。
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=dropout)

        # Transformer 中间层维度一般设为 embed_dim 的若干倍，这里默认 4 倍。
        hidden_dim = int(embed_dim * mlp_ratio)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        # enable_nested_tensor=False 是为了避免 norm_first=True 时 PyTorch 打无关 warning。
        self.blocks = nn.TransformerEncoder(
            encoder_layer,
            num_layers=depth,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self._init_weights()

    def _init_weights(self):
        """按 ViT/BEiT 常用方式初始化 token、位置编码和线性层。"""
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward_features(self, x, bool_masked_pos=None):
        # 先把图片切成 patch token：[B, C, H, W] -> [B, N, D]。
        x = self.patch_embed(x)
        batch_size, num_patches, _ = x.shape

        if bool_masked_pos is not None:
            if bool_masked_pos.shape != (batch_size, num_patches):
                raise ValueError("bool_masked_pos must have shape [batch_size, num_patches]")

            # bool_masked_pos 为 True 的位置会被 mask_token 替换。
            # 这样模型看不到原 patch，只能通过上下文去重建它。
            mask_token = self.mask_token.expand(batch_size, num_patches, -1)
            x = torch.where(bool_masked_pos.unsqueeze(-1), mask_token, x)

        # 在 patch token 前面拼接 cls token，作为整张图片的全局 token。
        cls_token = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_token, x), dim=1)

        # 加位置编码后送入 Transformer encoder。
        x = x + self.pos_embed
        x = self.pos_drop(x)
        x = self.blocks(x)
        x = self.norm(x)
        return x

    def forward(self, x):
        x = self.forward_features(x)

        # 返回 cls token，第二阶段把它接到分类层上。
        return x[:, 0]


class BEiTStage1(nn.Module):
    """第一阶段：BEiT masked image modeling 预训练。"""

    def __init__(
        self,
        image_size=32,
        patch_size=4,
        in_channels=3,
        embed_dim=192,
        depth=6,
        num_heads=3,
        mlp_ratio=4.0,
        dropout=0.0,
        mask_ratio=0.4,
    ):
        super(BEiTStage1, self).__init__()
        self.encoder = BEiTEncoder(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )

        # 重建头把每个 patch token 映射回原 patch 的像素维度。
        # 这里是学习版实现：直接预测被 mask patch 的归一化像素值。
        self.reconstruct_head = nn.Linear(embed_dim, self.encoder.patch_embed.patch_dim)
        self.image_size = image_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.num_patches = self.encoder.num_patches
        self.mask_ratio = mask_ratio

    def patchify(self, imgs):
        """把图片拆成 patch 像素序列，作为第一阶段重建目标。"""
        batch_size, channels, height, width = imgs.shape
        if height != self.image_size or width != self.image_size:
            raise ValueError("input image size must match model image_size")

        patch_size = self.patch_size
        grid_size = self.image_size // patch_size

        # [B, C, H, W] -> [B, grid, grid, patch, patch, C]
        # 再展平成 [B, num_patches, patch_dim]。
        x = imgs.reshape(batch_size, channels, grid_size, patch_size, grid_size, patch_size)
        x = x.permute(0, 2, 4, 3, 5, 1)
        x = x.reshape(batch_size, grid_size * grid_size, patch_size * patch_size * channels)
        return x

    def random_mask(self, batch_size, device):
        """为每张图片随机选择一部分 patch 进行遮挡。"""
        num_mask = int(round(self.num_patches * self.mask_ratio))
        num_mask = max(0, min(self.num_patches, num_mask))
        mask = torch.zeros(batch_size, self.num_patches, dtype=torch.bool, device=device)
        if num_mask == 0:
            return mask

        noise = torch.rand(batch_size, self.num_patches, device=device)
        ids_shuffle = torch.argsort(noise, dim=1)

        # 每一行取随机排序后的前 num_mask 个位置，标记为 True。
        mask.scatter_(1, ids_shuffle[:, :num_mask], True)
        return mask

    def forward(self, x, bool_masked_pos=None):
        if bool_masked_pos is None:
            bool_masked_pos = self.random_mask(x.size(0), x.device)

        # encoder 看到的是 mask_token 替换后的 token 序列。
        tokens = self.encoder.forward_features(x, bool_masked_pos=bool_masked_pos)

        # 去掉第 0 个 cls token，只对 patch token 做重建。
        patch_tokens = tokens[:, 1:]
        pred = self.reconstruct_head(patch_tokens)
        target = self.patchify(x).detach()

        # 只在被 mask 的 patch 上计算重建 loss，这也是 masked modeling 的核心。
        if bool_masked_pos.any():
            loss = F.mse_loss(pred[bool_masked_pos], target[bool_masked_pos])
        else:
            loss = F.mse_loss(pred, target)

        return loss, pred, target, bool_masked_pos


class BEiTStage2(nn.Module):
    """第二阶段：加载 BEiT encoder，接一个线性分类头做分类。"""

    def __init__(
        self,
        num_class,
        image_size=32,
        patch_size=4,
        in_channels=3,
        embed_dim=192,
        depth=6,
        num_heads=3,
        mlp_ratio=4.0,
        dropout=0.0,
        freeze_encoder=True,
    ):
        super(BEiTStage2, self).__init__()
        self.encoder = BEiTEncoder(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )

        # 分类头输入 cls token 特征，输出类别数维度的 logits。
        self.fc = nn.Linear(embed_dim, num_class)
        self.freeze_encoder = freeze_encoder

        if self.freeze_encoder:
            # 线性评估时冻结 encoder，只训练最后的 fc 分类层。
            for param in self.encoder.parameters():
                param.requires_grad = False

    def train(self, mode=True):
        super(BEiTStage2, self).train(mode)
        if self.freeze_encoder:
            # 冻结 encoder 时保持 eval 状态，避免 dropout 等训练态行为影响特征。
            self.encoder.eval()
        return self

    def forward(self, x):
        # encoder 返回 cls token 特征，再交给 fc 做分类。
        feature = self.encoder(x)
        out = self.fc(feature)
        return out
