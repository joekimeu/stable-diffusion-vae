import math
import os
import shutil
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import train_test_split

# ---------------------------------------------------
# MySelfAttention
# ---------------------------------------------------
class MySelfAttention(nn.Module):
    def __init__(self, num_heads, embed_dim, in_bias=True, out_bias=True):
        super().__init__()
        # I'm splitting all input channels into queries, keys, values in one go
        self.in_projection = nn.Linear(embed_dim, 3 * embed_dim, bias=in_bias)
        
        # This projection mixes all heads back into the final embedding dimension
        self.out_projection = nn.Linear(embed_dim, embed_dim, bias=out_bias)
        
        # The dimension each head processes
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

    def forward(self, x, apply_causal_mask=False):
        # x is shaped like (batch_size, seq_len, embed_dim)
        bsz, seq_len, dim = x.shape

        # We'll soon reshape q, k, and v to have separate head dimensions
        qkv = self.in_projection(x)  # shape: (bsz, seq_len, 3*dim)
        q, k, v = torch.chunk(qkv, 3, dim=-1)  # three splits along last dim

        # Reshape for multi-head: (bsz, num_heads, seq_len, head_dim)
        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Matrix multiplication for attention weights: (bsz, num_heads, seq_len, seq_len)
        attn_weights = q @ k.transpose(-1, -2)

        # Apply the optional causal mask
        if apply_causal_mask:
            # create a triangular mask where positions cannot attend to future tokens
            mask = torch.ones_like(attn_weights, dtype=torch.bool).triu(1)
            attn_weights.masked_fill_(mask, float('-inf'))

        # scale by sqrt(head_dim) to avoid blowing up values
        attn_weights /= math.sqrt(self.head_dim)

        # Softmax over the last dimension (the seq_len dimension)
        attn_scores = F.softmax(attn_weights, dim=-1)

        # Weighted sum of values: (bsz, num_heads, seq_len, head_dim)
        context = attn_scores @ v

        # put heads back along seq_len dimension: (bsz, seq_len, num_heads, head_dim)
        context = context.transpose(1, 2)

        # reshape to combine heads: (bsz, seq_len, dim)
        context = context.reshape(bsz, seq_len, dim)

        # final linear projection to get back to original embed_dim
        output = self.out_projection(context)
        return output

# ---------------------------------------------------
# MyAttentionBlock
# ---------------------------------------------------
class MyAttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # normalizing 2D stuff so that the attention doesn't get weird
        self.norm = nn.GroupNorm(32, channels)
        # single-head attention is enough here
        self.attn = MySelfAttention(num_heads=1, embed_dim=channels)

    def forward(self, x):
        # x: (batch_size, channels, height, width)
        skip = x.clone()  # keep a copy for our residual connection

        # step 1: prep input for attention
        x = self.norm(x)
        b, c, h, w = x.shape
        
        # Flatten the spatial dimensions for applying attention
        x = x.view(b, c, h * w).transpose(1, 2)  # (b, h*w, c)

        # step 2: do self-attn (no causal mask)
        x = self.attn(x, apply_causal_mask=False)

        # step 3: reshape back to original
        x = x.transpose(1, 2).view(b, c, h, w)

        # step 4: add skip-connection
        x += skip
        return x

# ---------------------------------------------------
# MyResidualBlock
# ---------------------------------------------------
class MyResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        # because group norm with 32 groups has been working well in practice
        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

        self.norm2 = nn.GroupNorm(32, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

        # in case of dimension mismatch, we do a small 1x1 conv to match shapes
        if in_ch == out_ch:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x):
        # store the original so we can add it back later
        identity = x.clone()

        # apply group norm + SELU + conv
        x = self.norm1(x)
        x = F.selu(x)
        x = self.conv1(x)

        # do it again
        x = self.norm2(x)
        x = self.conv2(x)

        # add in the possibly reshaped identity
        return x + self.shortcut(identity)

# ---------------------------------------------------
# MyEncoder
# ---------------------------------------------------
class MyEncoder(nn.Sequential):
    def __init__(self):
        """
        This encoder progressively downsamples the input image and transforms it 
        into a smaller latent representation (with mean and log-variance channels 
        for sampling).
        """
        super().__init__(
            nn.Conv2d(3, 128, kernel_size=3, padding=1),
            MyResidualBlock(128, 128),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=0),
            MyResidualBlock(128, 256),
            MyResidualBlock(256, 256),
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=0),
            MyResidualBlock(256, 512),
            MyResidualBlock(512, 512),
            nn.Conv2d(512, 512, kernel_size=3, stride=2, padding=0),
            MyResidualBlock(512, 512),
            MyResidualBlock(512, 512),
            MyResidualBlock(512, 512),
            MyAttentionBlock(512),
            MyResidualBlock(512, 512),
            nn.GroupNorm(32, 512),
            nn.SiLU(),
            nn.Conv2d(512, 8, kernel_size=3, padding=1),
            nn.Conv2d(8, 8, kernel_size=1, padding=0)
        )

    def forward(self, x):
        # If we don't pad carefully here, the strides might break the shapes
        for module in self:
            # whenever the stride is 2, let's do a little spatial padding
            if isinstance(module, nn.Conv2d) and module.stride == (2, 2):
                # padding order: (left, right, top, bottom)
                x = F.pad(x, (0, 1, 0, 1))
            x = module(x)

        # we've arrived at shape (bsz, 8, h/8, w/8)
        # now chunk into mean + log_variance
        mean, logvar = torch.chunk(x, 2, dim=1)

        # clamp the logvar so we don't get overflows
        logvar = torch.clamp(logvar, -30, 20)

        # sampling trick: z = mean + std * eps
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mean + eps * std

        # scale it because stable diffusion does it (or so I've read)
        z *= 0.18215

        return z

# ---------------------------------------------------
# MyDecoder
# ---------------------------------------------------
class MyDecoder(nn.Sequential):
    def __init__(self):
        """
        This decoder takes a latent representation (4 channels, height/8, width/8),
        scales it back up, and reconstructs an RGB image.
        """
        super().__init__(
            nn.Conv2d(4, 512, kernel_size=3, padding=1),
            MyResidualBlock(512, 512),
            MyAttentionBlock(512),
            MyResidualBlock(512, 512),
            MyResidualBlock(512, 512),
            MyResidualBlock(512, 512),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            MyResidualBlock(512, 512),
            MyResidualBlock(512, 512),
            MyResidualBlock(512, 512),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            MyResidualBlock(512, 256),
            MyResidualBlock(256, 256),
            MyResidualBlock(256, 256),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            MyResidualBlock(256, 128),
            MyResidualBlock(128, 128),
            MyResidualBlock(128, 128),
            nn.GroupNorm(32, 128),
            nn.SiLU(),
            nn.Conv2d(128, 3, kernel_size=3, padding=1),
        )

    def forward(self, x):
        # remove the scaling that the encoder applied
        x = x / 0.18215

        # pass through layers
        for module in self:
            x = module(x)

        # output shape: (bsz, 3, H, W)
        return x
