import torch.nn as nn

from flownav.models.visual_decoder import FutureRGBDecoder, VisualTokenizer


class NoMaD(nn.Module):
    def __init__(self, vision_encoder, noise_pred_net, *, rgb_horizon: int | None = None):
        super(NoMaD, self).__init__()

        self.vision_encoder = vision_encoder
        self.noise_pred_net = noise_pred_net
        self.visual_tokenizer = None
        self.visual_decoder = None
        if rgb_horizon is not None:
            dim = vision_encoder.num_rgb_features
            self.visual_tokenizer = VisualTokenizer(dim=dim)
            self.visual_decoder = FutureRGBDecoder(horizon=rgb_horizon, dim=dim)

    def forward(self, func_name, **kwargs):
        if func_name == "vision_encoder":
            output = self.vision_encoder(
                obs_rgb=kwargs["obs_rgb"],
                obs_depth=kwargs["obs_depth"],
                obs_semantic=kwargs["obs_semantic"],
            )
        elif func_name == "visual_token":
            if self.visual_tokenizer is None:
                raise RuntimeError("Enable future_rgb to extract the visual token")
            output = self.visual_tokenizer(kwargs["memory_tokens"])
        elif func_name == "future_rgb":
            if self.visual_decoder is None:
                raise RuntimeError("Enable future_rgb to predict RGB frames")
            output = self.visual_decoder(kwargs["visual_token"])
        elif func_name == "noise_pred_net":
            output = self.noise_pred_net(
                sample=kwargs["sample"],
                timestep=kwargs["timestep"],
                cond=kwargs["global_cond"],
                # global_cond=kwargs["global_cond"],
            )
        else:
            raise NotImplementedError
        return output

