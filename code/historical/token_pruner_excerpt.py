import math
import torch
from torch import nn
from torch.nn import functional as F

class TokenPruner(nn.Module):
    def __init__(
        self,
        config,
        num_patches,
    ):
        super().__init__()
        self.num_patches = num_patches
        self.noise_scale = None
        self.scale_factor = 1 / math.sqrt(config.hidden_size)

    def set_noise_scale(self, noise_scale):
        self.noise_scale = noise_scale

    def rms_norm(self, hidden_states, eps=1e-6):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + eps)
        return hidden_states.to(input_dtype)

    def get_score(self, patches, prompts):
        patches = self.rms_norm(patches)
        prompts = self.rms_norm(prompts)

        queries = F.scaled_dot_product_attention(patches, prompts, prompts)
        queries = self.rms_norm(queries)
        score = queries @ patches.transpose(-2, -1) * self.scale_factor

        return score

    def score_to_mask(self, score):
        bsz = score.shape[0]

        mask = torch.zeros(bsz, self.num_patches, dtype=torch.bool, device=score.device)

        indices = score.argmax(-1)
        batch_indices = torch.arange(bsz, device=score.device).unsqueeze(1).expand_as(indices)

        mask[batch_indices, indices] = True
        
        return mask
