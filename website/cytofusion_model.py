"""CytoFusionNet-v2 architecture, copied unchanged from the training notebook (used only to export the ONNX file)."""
import math, torch, torch.nn as nn, torch.nn.functional as F, timm

CLASSES = ["Superficial-Intermediate", "Parabasal", "Metaplastic", "Koilocytotic", "Dyskeratotic"]
NC = len(CLASSES)
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
class CFG:                      # only the values the model code reads
    IMG_SIZE = 224; DROPOUT = 0.3; DROP_PATH = 0.1; PRETRAINED = False
HYBRID = dict(cnn="convnext_tiny", vit="swin_tiny_patch4_window7_224", dim=384, heads=6)

def create_backbone(name, **kw):
    try: return timm.create_model(name, pretrained=CFG.PRETRAINED, drop_path_rate=CFG.DROP_PATH, **kw)
    except TypeError: return timm.create_model(name, pretrained=CFG.PRETRAINED, **kw)

def to_tokens(f, nf):
    if f.ndim == 4:
        if f.shape[1] == nf: return f.flatten(2).transpose(1, 2)          # NCHW
        return f.reshape(f.shape[0], -1, f.shape[-1])                      # NHWC (Swin)
    return f                                                               # (B, N, C) (ViT)

class CrossAttnBlock(nn.Module):
    def __init__(self, d, h, drop=0.1):
        super().__init__()
        self.nq, self.nkv, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
    def forward(self, q, kv):
        kv = self.nkv(kv)
        q = q + self.attn(self.nq(q), kv, kv, need_weights=False)[0]
        return q + self.ffn(self.n2(q))

class CytoFusionNet(nn.Module):
    """fusion in {'xattn' (full model), 'gated', 'concat'}"""
    def __init__(self, cnn, vit, dim=384, heads=6, fusion="xattn"):
        super().__init__()
        self.fusion = fusion
        self.cnn, self.vit = create_backbone(cnn, num_classes=0), create_backbone(vit, num_classes=0)
        self.cnn.eval(); self.vit.eval()
        with torch.no_grad():
            z = torch.zeros(1, 3, CFG.IMG_SIZE, CFG.IMG_SIZE)
            tc = to_tokens(self.cnn.forward_features(z), self.cnn.num_features)
            tv = to_tokens(self.vit.forward_features(z), self.vit.num_features)
        self.proj_c = nn.Sequential(nn.LayerNorm(tc.shape[-1]), nn.Linear(tc.shape[-1], dim))
        self.proj_v = nn.Sequential(nn.LayerNorm(tv.shape[-1]), nn.Linear(tv.shape[-1], dim))
        self.pos_c = nn.Parameter(torch.zeros(1, tc.shape[1], dim)); nn.init.trunc_normal_(self.pos_c, std=.02)
        self.pos_v = nn.Parameter(torch.zeros(1, tv.shape[1], dim)); nn.init.trunc_normal_(self.pos_v, std=.02)
        if fusion == "xattn":
            self.c2v, self.v2c = CrossAttnBlock(dim, heads), CrossAttnBlock(dim, heads)
        if fusion in ("xattn", "gated"):
            self.gate = nn.Linear(2 * dim, dim)
        else:
            self.mix = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU())
        self.norm = nn.LayerNorm(dim)
        self.embed_dim = dim
        self.head = nn.Sequential(nn.Dropout(CFG.DROPOUT), nn.Linear(dim, NC))
        self.mean, self.std = IMNET_MEAN, IMNET_STD
        self.cam_root = self.cnn
        self.last_gate = None

    def extract(self, x):
        c = self.proj_c(to_tokens(self.cnn.forward_features(x), self.cnn.num_features)) + self.pos_c
        v = self.proj_v(to_tokens(self.vit.forward_features(x), self.vit.num_features)) + self.pos_v
        if self.fusion == "xattn":
            c, v = self.c2v(c, v), self.v2c(v, c)
        cb, vb = c.mean(1), v.mean(1)
        if self.fusion == "concat":
            return self.norm(self.mix(torch.cat([cb, vb], 1)))
        g = torch.sigmoid(self.gate(torch.cat([cb, vb], 1)))
        self.last_gate = g.detach().mean(1)
        return self.norm(g * cb + (1 - g) * vb)

    def forward(self, x): return self.head(self.extract(x))
    def param_groups(self):
        bb = list(self.cnn.parameters()) + list(self.vit.parameters()); ids = {id(p) for p in bb}
        return [{"params": bb, "lr": CFG.LR_BACKBONE},
                {"params": [p for p in self.parameters() if id(p) not in ids], "lr": CFG.LR_HEAD}]

class CytoFusionNetV2(CytoFusionNet):
    """Proposed model. Residual cross-attention with a learnable scale, auxiliary heads on both
    branches, fixed equal-weight combination of the three heads, warm start from the single branches."""
    def __init__(self, cnn, vit, dim=384, heads=6, fusion="xattn"):
        super().__init__(cnn, vit, dim, heads, fusion)
        self.aux_c = nn.Sequential(nn.Dropout(CFG.DROPOUT), nn.Linear(dim, NC))
        self.aux_v = nn.Sequential(nn.Dropout(CFG.DROPOUT), nn.Linear(dim, NC))
        if fusion == "xattn":
            self.gamma_c = nn.Parameter(torch.full((dim,), 1e-2))
            self.gamma_v = nn.Parameter(torch.full((dim,), 1e-2))

    def features(self, x):
        c = self.proj_c(to_tokens(self.cnn.forward_features(x), self.cnn.num_features)) + self.pos_c
        v = self.proj_v(to_tokens(self.vit.forward_features(x), self.vit.num_features)) + self.pos_v
        aux = (self.aux_c(c.mean(1)), self.aux_v(v.mean(1)))
        if self.fusion == "xattn":
            c, v = (c + self.gamma_c * (self.c2v(c, v) - c), v + self.gamma_v * (self.v2c(v, c) - v))
        cb, vb = c.mean(1), v.mean(1)
        if self.fusion == "concat":
            return self.norm(self.mix(torch.cat([cb, vb], 1))), aux
        g = torch.sigmoid(self.gate(torch.cat([cb, vb], 1)))
        self.last_gate = g.detach().mean(1)
        return self.norm(g * cb + (1 - g) * vb), aux

    def heads(self, x):
        z, aux = self.features(x)
        return z, (self.head(z), *aux)

    def forward(self, x):
        _, hs = self.heads(x)
        return torch.stack([F.log_softmax(h.float(), 1) for h in hs]).logsumexp(0) - math.log(len(hs))

def build_cytofusionnet_v2():
    h = HYBRID
    return CytoFusionNetV2(h["cnn"], h["vit"], h["dim"], h["heads"], "xattn")
