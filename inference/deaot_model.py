from dataclasses import dataclass
from typing import List, NamedTuple, Optional, Tuple
import torch
from torch import Tensor, nn
import torch.nn.functional as F
 
 
# ==============================================================================
# Normalization & Basic Ops
# ==============================================================================
 
class FrozenBatchNorm2d(nn.Module):
    def __init__(self, n: int, epsilon: float = 1e-5):
        super().__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n) - epsilon)
        self.epsilon = epsilon
 
    def forward(self, x: Tensor) -> Tensor:
        scale = self.weight * (self.running_var + self.epsilon).rsqrt()
        bias = self.bias - self.running_mean * scale
        return x * scale.reshape(1, -1, 1, 1) + bias.reshape(1, -1, 1, 1)
 
 
class GroupNorm1D(nn.Module):
    def __init__(self, indim: int, groups: int = 8):
        super().__init__()
        self.gn = nn.GroupNorm(groups, indim)
 
    def forward(self, x: Tensor) -> Tensor:
        return self.gn(x.permute(1, 2, 0)).permute(2, 0, 1)
 
 
class DWConv2d(nn.Module):
    def __init__(self, indim: int):
        super().__init__()
        self.conv = nn.Conv2d(indim, indim, kernel_size=5, padding=2, groups=indim, bias=False)
 
    def forward(self, x: Tensor, size_2d: Tuple[int, int]) -> Tensor:
        h, w = size_2d
        _, bs, c = x.size()
        x = x.view(h, w, bs, c).permute(2, 3, 0, 1)
        x = self.conv(x)
        return x.view(bs, c, h * w).permute(2, 0, 1)
 
 
class ConvGN(nn.Module):
    def __init__(self, indim: int, outdim: int, kernel_size: int, gn_groups: int = 8):
        super().__init__()
        self.conv = nn.Conv2d(indim, outdim, kernel_size, padding=kernel_size // 2)
        self.gn = nn.GroupNorm(gn_groups, outdim)
 
    def forward(self, x: Tensor) -> Tensor:
        return self.gn(self.conv(x))
 
 
def seq_to_2d(tensor: Tensor, size_2d: Tuple[int, int]) -> Tensor:
    h, w = size_2d
    _, n, c = tensor.size()
    return tensor.view(h, w, n, c).permute(2, 3, 0, 1).contiguous()
 
 
# ==============================================================================
# ResNet-50 Backbone (truncated at layer3)
# ==============================================================================
 
class Bottleneck(nn.Module):
    expansion = 4
 
    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: Optional[nn.Module] = None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = FrozenBatchNorm2d(planes)
 
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = FrozenBatchNorm2d(planes)
 
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = FrozenBatchNorm2d(planes * 4)
 
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
 
    def forward(self, x: Tensor) -> Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        return self.relu(out + residual)
 
 
class ResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.inplanes = 64
 
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = FrozenBatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
 
        self.layer1 = self._make_layer(64, 3, 1)
        self.layer2 = self._make_layer(128, 4, 2)
        self.layer3 = self._make_layer(256, 6, 2)
 
    def _make_layer(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * Bottleneck.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * Bottleneck.expansion, kernel_size=1, stride=stride, bias=False),
                FrozenBatchNorm2d(planes * Bottleneck.expansion),
            )
 
        layers = [Bottleneck(self.inplanes, planes, stride=stride, downsample=downsample)]
        self.inplanes = planes * Bottleneck.expansion
        for _ in range(1, blocks):
            layers.append(Bottleneck(self.inplanes, planes))
        return nn.Sequential(*layers)
 
    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
 
        f4 = self.layer1(x)
        f8 = self.layer2(f4)
        f16 = self.layer3(f8)
        return f4, f8, f16
 
 
# ==============================================================================
# Attention Modules
# ==============================================================================
 
class GatedPropagation(nn.Module):
    def __init__(
        self,
        d_qk: int,
        d_vu: int,
        num_head: int = 8,
        dropout: float = 0.0,
        use_linear: bool = True,
        d_att: Optional[int] = None,
        expand_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        self.d_vu = d_vu
        self.num_head = num_head
        self.expand_d_vu = int(d_vu * expand_ratio)
        self.d_att = d_qk // num_head if d_att is None else d_att
        self.hidden_dim = self.expand_d_vu // num_head
        self.temperature = self.d_att**0.5
        self.use_linear = use_linear
        self.d_middle = self.d_att * num_head
 
        if use_linear:
            self.linear_QK = nn.Linear(d_qk, self.d_middle)
            half_d_vu = self.hidden_dim * num_head // 2
            self.linear_V1 = nn.Linear(d_vu // 2, half_d_vu)
            self.linear_V2 = nn.Linear(d_vu // 2, half_d_vu)
            self.linear_U1 = nn.Linear(d_vu // 2, half_d_vu)
            self.linear_U2 = nn.Linear(d_vu // 2, half_d_vu)
 
        self.dw_conv = DWConv2d(self.expand_d_vu)
        self.projection = nn.Linear(self.expand_d_vu, d_vu)
 
    def forward(self, Q: Tensor, K: Tensor, V: Tensor, U: Tensor, size_2d: Tuple[int, int]) -> Tuple[Tensor, Optional[Tensor]]:
        length, batch_size, _ = Q.size()
 
        if self.use_linear:
            Q = K = self.linear_QK(Q)
            V1, V2 = torch.split(V, self.d_vu // 2, dim=-1)
            V = F.silu(torch.cat([self.linear_V1(V1), self.linear_V2(V2)], dim=-1))
            U1, U2 = torch.split(U, self.d_vu // 2, dim=-1)
            U = F.silu(torch.cat([self.linear_U1(U1), self.linear_U2(U2)], dim=-1))
 
        Q = Q / self.temperature
        Q = Q.view(-1, batch_size, self.num_head, self.d_att).permute(1, 2, 0, 3)
        K = K.view(-1, batch_size, self.num_head, self.d_att).permute(1, 2, 0, 3)
        V = V.view(-1, batch_size, self.num_head, self.hidden_dim).permute(1, 2, 0, 3)
 
        output = F.scaled_dot_product_attention(Q, K, V, scale=1.0).permute(2, 0, 1, 3)
        output = output.reshape(length, batch_size, self.expand_d_vu)
        output = output * U
        output = self.dw_conv(output, size_2d)
 
        return self.projection(output), None
 
 
class LocalGatedPropagation(nn.Module):
    def __init__(
        self,
        d_qk: int,
        d_vu: int,
        num_head: int,
        dropout: float = 0.0,
        max_dis: int = 7,
        dilation: int = 1,
        use_linear: bool = True,
        d_att: Optional[int] = None,
        expand_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        self.d_qk = d_qk
        self.d_vu = d_vu
        self.num_head = num_head
        self.dilation = dilation
        self.max_dis = max_dis
        self.window_size = 2 * max_dis + 1
 
        self.expand_d_vu = int(d_vu * expand_ratio)
        self.hidden_dim = self.expand_d_vu // num_head
        self.d_att = d_qk // num_head if d_att is None else d_att
        self.temperature = self.d_att**0.5
        self.use_linear = use_linear
        self.d_middle = self.d_att * num_head
 
        if use_linear:
            self.linear_QK = nn.Conv2d(d_qk, self.d_middle, kernel_size=1)
            self.linear_V = nn.Conv2d(d_vu, self.expand_d_vu, kernel_size=1, groups=2)
            self.linear_U = nn.Conv2d(d_vu, self.expand_d_vu, kernel_size=1, groups=2)
 
        self.relative_emb_k = nn.Conv2d(
            self.d_middle, num_head * self.window_size * self.window_size, kernel_size=1, groups=num_head
        )
 
        self.dw_conv = DWConv2d(self.expand_d_vu)
        self.projection = nn.Linear(self.expand_d_vu, d_vu)
 
        self._window_cache = None
 
    def forward(self, q: Tensor, k: Tensor, v: Tensor, u: Tensor, size_2d: Tuple[int, int]) -> Tuple[Tensor, Tensor]:
        n, _, h, w = v.size()
        ws = self.window_size * self.window_size
 
        if self.use_linear:
            q = k = self.linear_QK(q)
            v = F.silu(self.linear_V(v))
            u = F.silu(self.linear_U(u))
 
            if self.num_head > 1:
                v = v.view(-1, 2, self.num_head, self.hidden_dim // 2, h * w).permute(0, 2, 1, 3, 4).reshape(n, -1, h, w)
                u = u.view(-1, 2, self.num_head, self.hidden_dim // 2, h * w).permute(4, 0, 2, 1, 3).reshape(h * w, n, -1)
            else:
                u = u.permute(2, 3, 0, 1).reshape(h * w, n, -1)
 
        if self.num_head != 1:
            raise NotImplementedError("Local attention assumes num_head=1.")
 
        hw = h * w
        idx, valid = self._window_index(h, w, v.device)  # both (hw, ws)
        idx = idx.expand(n, -1, -1)
 
        relative_emb = self.relative_emb_k(q).view(n, ws, hw)
 
        # All-pairs similarity (hw x hw), then keep only the window entries.
        # fp32 to match the precision of the old fp32 sum.
        with torch.autocast(device_type=v.device.type, enabled=False):
            sim = torch.bmm(
                (q.flatten(2).float() / self.temperature).transpose(1, 2),
                k.flatten(2).float(),
            )
        qk = sim.gather(2, idx).transpose(1, 2) + relative_emb  # (n, ws, hw)
        qk = qk.masked_fill(~valid.T, -1e8 if qk.dtype == torch.float32 else -1e4)
        local_attention = torch.softmax(qk, dim=1)
 
        # Put the window weights back into a (hw x hw) matrix: one matmul, no unfold of V.
        weights = local_attention.transpose(1, 2) * valid
        dense = weights.new_zeros(n, hw, hw).scatter_add_(2, idx, weights)
        output = torch.bmm(dense, v.flatten(2).transpose(1, 2)).transpose(0, 1).contiguous()
 
        output = output * u
        output = self.dw_conv(output, size_2d)
        output = self.projection(output)
 
        return output, local_attention.unsqueeze(1)
 
    def _window_index(self, h: int, w: int, device: torch.device) -> Tuple[Tensor, Tensor]:
        """Neighbor indices and in-bounds flags for every position, cached per size."""
        if self._window_cache is None or self._window_cache[0] != (h, w, device):
            off = torch.arange(-self.max_dis, self.max_dis + 1, device=device) * self.dilation
            dy, dx = torch.meshgrid(off, off, indexing="ij")
            y, x = torch.meshgrid(
                torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
            )
            ny = y.reshape(-1, 1) + dy.reshape(1, -1)
            nx = x.reshape(-1, 1) + dx.reshape(1, -1)
            valid = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
            idx = ny.clamp(0, h - 1) * w + nx.clamp(0, w - 1)
            self._window_cache = ((h, w, device), idx, valid)
        return self._window_cache[1], self._window_cache[2]
 
 
# ==============================================================================
# FPN Decoder
# ==============================================================================
 
class FPNSegmentationHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = ConvGN(512, 256, 1)
 
        self.conv_16x = ConvGN(256, 256, 3)
        self.conv_8x = ConvGN(256, 128, 3)
        self.conv_4x = ConvGN(128, 128, 3)
 
        self.adapter_16x = nn.Conv2d(1024, 256, 1)
        self.adapter_8x = nn.Conv2d(512, 256, 1)
        self.adapter_4x = nn.Conv2d(256, 128, 1)
 
        self.conv_out = nn.Conv2d(128, 11, 1)
 
    def forward(self, x: Tensor, f4: Tensor, f8: Tensor, f16: Tensor) -> Tensor:
        x = F.relu_(self.conv_in(x))
        x = F.relu_(self.conv_16x(self.adapter_16x(f16) + x))
        x = F.interpolate(x, size=f8.shape[-2:], mode="bilinear", align_corners=True)
        x = F.relu_(self.conv_8x(self.adapter_8x(f8) + x))
        x = F.interpolate(x, size=f4.shape[-2:], mode="bilinear", align_corners=True)
        x = F.relu_(self.conv_4x(self.adapter_4x(f4) + x))
        return self.conv_out(x)
 
 
# ==============================================================================
# Dual-Branch Gated Propagation Transformer (LSTT)
# ==============================================================================
 
class Memory(NamedTuple):
    k: Tensor
    v: Tensor
    id_v: Optional[Tensor]
 
 
class LayerMemories(NamedTuple):
    curr: Memory
    long: Memory
    short: Memory
 
 
class GatedPropagationModule(nn.Module):
    def __init__(self, layer_idx: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(256)
        self.linear_QV = nn.Linear(256, 640)  # 128 Q/K + 512 V
        self.linear_U = nn.Linear(256, 512)
 
        if layer_idx == 0:
            self.linear_ID_V = nn.Linear(256, 512)
        else:
            self.id_norm1 = nn.LayerNorm(256)
            self.linear_ID_V = nn.Linear(512, 512)
            self.linear_ID_U = nn.Linear(256, 512)
 
        self.long_term_attn = GatedPropagation(
            d_qk=256, d_vu=512, num_head=1, use_linear=False, d_att=128, expand_ratio=2.0
        )
        self.short_term_attn = LocalGatedPropagation(
            d_qk=256, d_vu=512, num_head=1, dilation=1, use_linear=False, d_att=128, max_dis=7, expand_ratio=2.0
        )
 
        self.norm2 = nn.LayerNorm(256)
        self.id_norm2 = nn.LayerNorm(256)
        self.self_attn = GatedPropagation(
            d_qk=512, d_vu=512, num_head=1, d_att=128, expand_ratio=2.0
        )
 
    def fuse_key_value_id(self, value: Optional[Tensor], id_emb: Tensor) -> Tensor:
        if value is not None:
            return F.silu(self.linear_ID_V(torch.cat([value, id_emb], dim=2)))
        return F.silu(self.linear_ID_V(id_emb))
 
    def forward(
        self,
        tgt: Tensor,
        tgt_id: Optional[Tensor] = None,
        long_term_memory: Optional[Memory] = None,
        short_term_memory: Optional[Memory] = None,
        curr_id_emb: Optional[Tensor] = None,
        size_2d: Tuple[int, int] = (30, 30),
    ) -> Tuple[Tensor, Tensor, LayerMemories]:
        _tgt = self.norm1(tgt)
        curr_Q, curr_V = torch.split(self.linear_QV(_tgt), [128, 512], dim=2)
        curr_K = curr_Q
        curr_V = F.silu(curr_V)
        curr_U = self.linear_U(_tgt)
        local_Q = seq_to_2d(curr_Q, size_2d)
 
        if tgt_id is None:
            tgt_id = torch.zeros_like(_tgt)
            cat_curr_U = torch.cat([F.silu(curr_U), torch.ones_like(curr_U)], dim=-1)
            curr_ID_V = None
        else:
            _tgt_id = self.id_norm1(tgt_id)
            curr_ID_V = _tgt_id
            curr_ID_U = self.linear_ID_U(_tgt_id)
            cat_curr_U = F.silu(torch.cat([curr_U, curr_ID_U], dim=-1))
 
        if curr_id_emb is not None:
            global_K, global_V = curr_K, curr_V
            local_K = seq_to_2d(global_K, size_2d)
            local_V = seq_to_2d(global_V, size_2d)
            global_ID_V = self.fuse_key_value_id(curr_ID_V, curr_id_emb)
            local_ID_V = seq_to_2d(global_ID_V, size_2d)
        else:
            global_K, global_V, global_ID_V = long_term_memory
            local_K, local_V, local_ID_V = short_term_memory
 
        cat_global_V = torch.cat([global_V, global_ID_V], dim=-1)
        cat_local_V = torch.cat([local_V, local_ID_V], dim=1)
 
        cat_tgt2, _ = self.long_term_attn(curr_Q, global_K, cat_global_V, cat_curr_U, size_2d)
        cat_tgt3, _ = self.short_term_attn(local_Q, local_K, cat_local_V, cat_curr_U, size_2d)
 
        tgt2, tgt_id2 = torch.split(cat_tgt2, 256, dim=-1)
        tgt3, tgt_id3 = torch.split(cat_tgt3, 256, dim=-1)
 
        tgt = tgt + tgt2 + tgt3
        tgt_id = tgt_id + tgt_id2 + tgt_id3
 
        _tgt = self.norm2(tgt)
        _tgt_id = self.id_norm2(tgt_id)
        qkv = torch.cat([_tgt, _tgt_id], dim=-1)
 
        cat_self, _ = self.self_attn(qkv, qkv, qkv, qkv, size_2d)
        tgt2, tgt_id2 = torch.split(cat_self, 256, dim=-1)
 
        tgt = tgt + tgt2
        tgt_id = tgt_id + tgt_id2
 
        memories = LayerMemories(
            curr=Memory(curr_K, curr_V, curr_ID_V),
            long=Memory(global_K, global_V, global_ID_V),
            short=Memory(local_K, local_V, local_ID_V),
        )
        return tgt, tgt_id, memories
 
 
class DualBranchGPM(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([
            GatedPropagationModule(0),
            GatedPropagationModule(1),
            GatedPropagationModule(2),
        ])
        # Keeps checkpoint-compatible parameter naming:
        # LSTT.decoder_norms.0.gn.weight / .bias
        self.decoder_norms = nn.ModuleList([GroupNorm1D(512, groups=2)])
 
    def forward(
        self,
        tgt: Tensor,
        long_term_memories: Optional[Tuple[Memory, ...]],
        short_term_memories: Optional[Tuple[Memory, ...]],
        curr_id_emb: Optional[Tensor] = None,
        size_2d: Tuple[int, int] = (30, 30),
    ) -> Tuple[Tensor, List[LayerMemories]]:
        output = tgt
        output_id = None
        all_memories: List[LayerMemories] = []
 
        for idx, layer in enumerate(self.layers):
            output, output_id, memories = layer(
                output,
                output_id,
                long_term_memories[idx] if long_term_memories is not None else None,
                short_term_memories[idx] if short_term_memories is not None else None,
                curr_id_emb=curr_id_emb,
                size_2d=size_2d,
            )
            all_memories.append(memories)
 
        cat_output = self.decoder_norms[0](torch.cat([output, output_id], dim=2))
        return cat_output, all_memories
 
 
# ==============================================================================
# Top-Level Stateless DeAOT Model
# ==============================================================================
 
@dataclass(frozen=True)
class LSTTOutput:
    embeddings: Tensor
    curr_memories: Tuple[Memory, ...]
    long_memories: Tuple[Memory, ...]
    short_memories: Tuple[Memory, ...]
 
 
class DeAOT(nn.Module):
    def __init__(self, max_obj_num: int = 10):
        super().__init__()
        if max_obj_num != 10:
            raise ValueError(
                f"This checkpoint uses a fixed 11-channel head (max_obj_num=10), got {max_obj_num}."
            )
        self.max_obj_num = max_obj_num
        self.encoder = ResNet()
        self.encoder_projector = nn.Conv2d(1024, 256, kernel_size=1)
        self.LSTT = DualBranchGPM()
        self.decoder = FPNSegmentationHead()
        self.patch_wise_id_bank = nn.Conv2d(
            self.max_obj_num + 1, 256, kernel_size=17, stride=16, padding=8
        )
        self.id_norm = nn.LayerNorm(256)
        self._init_weight()
 
    def _init_weight(self) -> None:
        nn.init.xavier_uniform_(self.encoder_projector.weight)
        nn.init.orthogonal_(self.patch_wise_id_bank.weight.view(256, -1), gain=17**-2)
 
    def encode_image(self, img: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        f4, f8, f16 = self.encoder(img)
        proj = self.encoder_projector(f16)
        return f4, f8, f16, proj
 
    def get_id_emb(self, one_hot_mask: Tensor) -> Tensor:
        """Returns sequence-shaped identity embeddings: (HW, B, C)."""
        id_emb = self.patch_wise_id_bank(one_hot_mask)
        id_emb = self.id_norm(id_emb.permute(2, 3, 0, 1))
        h, w, b, c = id_emb.shape
        return id_emb.view(h * w, b, c)
 
    def fuse_memory_ids(
        self,
        curr_memories: Tuple[Memory, ...],
        curr_id_emb: Tensor,
    ) -> Tuple[Memory, ...]:
        """Fuses predicted identity embeddings into each LSTT layer's current memories."""
        fused = []
        for layer_idx, mem in enumerate(curr_memories):
            fused_id_v = self.LSTT.layers[layer_idx].fuse_key_value_id(mem.id_v, curr_id_emb)
            fused.append(Memory(mem.k, mem.v, fused_id_v))
        return tuple(fused)
 
    def decode_id_logits(
        self,
        lstt_emb: Tensor,
        shortcuts: Tuple[Tensor, Tensor, Tensor, Tensor],
    ) -> Tensor:
        f4, f8, f16, proj = shortcuts
        n, _, h, w = proj.size()
        lstt_feat = lstt_emb.view(h, w, n, -1).permute(2, 3, 0, 1)
        return self.decoder(lstt_feat, f4, f8, f16)
 
    def lstt_forward(
        self,
        curr_embs: Tuple[Tensor, Tensor, Tensor, Tensor],
        long_term_memories: Optional[Tuple[Memory, ...]],
        short_term_memories: Optional[Tuple[Memory, ...]],
        curr_id_emb: Optional[Tensor] = None,
        size_2d: Tuple[int, int] = (30, 30),
    ) -> LSTTOutput:
        proj = curr_embs[-1]
        n, c, h, w = proj.size()
        curr_emb = proj.view(n, c, h * w).permute(2, 0, 1)
        lstt_embs, lstt_memories = self.LSTT(
            curr_emb,
            long_term_memories,
            short_term_memories,
            curr_id_emb=curr_id_emb,
            size_2d=size_2d,
        )
        curr_mems, long_mems, short_mems = zip(*lstt_memories)
        return LSTTOutput(
            embeddings=lstt_embs,
            curr_memories=curr_mems,
            long_memories=long_mems,
            short_memories=short_mems,
        )