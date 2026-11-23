"""D3: Detection by Difference of Differences (Zheng et al., ICCV 2025).

Re-implementation that mirrors the official code (github.com/Zig-HS/D3, commit c798fbc,
models/D3_model.py) so every step can be explained and modified for the extra experiments.

Pipeline for one clip X of T frames (T=16 at 8 fps, i.e. 2 s):
  zero-order  F0[t]  = encoder(X[t])                      (T, N)
  first-order F1[k]  = ||F0[k+1] - F0[k]||_2  (or cosine) (T-1,)
  second-order F2[k] = F1[k] - F1[k-1]                    (T-2,)
  score             = std(F2)   (unbiased, as torch.std)  -> high = real, low = fake
The detector is training-free: the score itself is ranked (AP/AUC), no threshold is learned.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

HF_IDS = {
    'XCLIP-16': ('xclip', 'microsoft/xclip-base-patch16'),
    'XCLIP-32': ('xclip', 'microsoft/xclip-base-patch32'),
    'CLIP-16': ('clip', 'openai/clip-vit-base-patch16'),
    'CLIP-32': ('clip', 'openai/clip-vit-base-patch32'),
    'DINO-base': ('auto', 'facebook/dinov2-base'),
    'DINO-large': ('auto', 'facebook/dinov2-large'),
}
CNNS = ['ResNet-18', 'VGG-16', 'EfficientNet-b4', 'MobileNet-v3']
ENCODERS = list(HF_IDS) + CNNS


def build_encoder(name):
    if name in HF_IDS:
        kind, hf_id = HF_IDS[name]
        if kind == 'xclip':
            from transformers import XCLIPVisionModel
            return XCLIPVisionModel.from_pretrained(hf_id, use_safetensors=True)
        if kind == 'clip':
            from transformers import CLIPVisionModel
            return CLIPVisionModel.from_pretrained(hf_id, use_safetensors=True)
        from transformers import AutoModel
        return AutoModel.from_pretrained(hf_id, use_safetensors=True)
    # ImageNet CNNs: drop the classifier head, keep the pooled feature (as in the official code)
    if name == 'MobileNet-v3':
        import timm
        net = timm.create_model('mobilenetv3_large_100', pretrained=True)
        return nn.Sequential(*list(net.children())[:-1])
    import torchvision.models as tvm
    if name == 'ResNet-18':
        net = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
    elif name == 'VGG-16':
        net = tvm.vgg16(weights=tvm.VGG16_Weights.IMAGENET1K_V1)
    elif name == 'EfficientNet-b4':
        net = tvm.efficientnet_b4(weights=tvm.EfficientNet_B4_Weights.IMAGENET1K_V1)
    else:
        raise ValueError(name)
    return nn.Sequential(*list(net.children())[:-1])


class D3(nn.Module):
    def __init__(self, encoder='XCLIP-16', dist='l2'):
        super().__init__()
        self.name, self.dist = encoder, dist
        self.encoder = build_encoder(encoder).eval()

    @torch.no_grad()
    def features(self, x):
        """x: (B, T, 3, H, W) -> zero-order features (B, T, N)."""
        b, t, c, h, w = x.shape
        imgs = x.reshape(b * t, c, h, w)
        if self.name in HF_IDS:
            out = self.encoder(pixel_values=imgs).pooler_output
        else:
            out = self.encoder(imgs)
        return out.reshape(b, t, -1).float()

    @staticmethod
    def first_order(f0, dist='l2'):
        a, b = f0[:, :-1], f0[:, 1:]
        if dist == 'l2':
            return torch.norm(a - b, p=2, dim=-1)
        return F.cosine_similarity(a, b, dim=-1)

    @torch.no_grad()
    def forward(self, x):
        """Returns dict with the 2nd-order score (paper) and the 1st-order score (Table 8 ablation)."""
        f0 = self.features(x)
        f1 = self.first_order(f0, self.dist)          # (B, T-1)
        f2 = f1[:, 1:] - f1[:, :-1]                    # (B, T-2)
        return {'score2': f2.std(dim=1), 'score1': f1.std(dim=1), 'f1': f1, 'f2': f2}
