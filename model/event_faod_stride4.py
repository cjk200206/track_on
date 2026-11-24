"""FAOD with alignment, fusion, and dense recurrence at stride 4."""

import torch
from torch.utils.checkpoint import checkpoint

from model.event_faod import FAODEventFusion


class FAODStride4EventFusion(FAODEventFusion):
    def __init__(self, event_channels, dim, encoder=None, with_cp=False):
        super().__init__(event_channels, dim, encoder)
        self.with_cp = with_cp
        # Reuse the stride-2 convolution to build F8 after stride-4 fusion.
        self.down8 = self.event_down
        del self.event_down

    def encode_events(self, events):
        return (self.encoder(events),)

    def step(self, rgb_features, event_features, img_ifnew, state):
        event4 = event_features[0]
        mask = torch.as_tensor(img_ifnew, device=event4.device, dtype=torch.bool)[:, None, None, None]
        state.anchor = (rgb_features if state.anchor is None else tuple(
            torch.where(mask, fresh, old) for fresh, old in zip(rgb_features, state.anchor)
        ))
        if self.with_cp and self.training and torch.is_grad_enabled():
            features, lstm = checkpoint(self._fuse_and_decode, state.anchor[0], event4,
                                        state.lstm, use_reentrant=False)
        else:
            features, lstm = self._fuse_and_decode(state.anchor[0], event4, state.lstm)
        # Update persistent state once; backward recomputes only the tensor function.
        state.lstm = lstm
        return features

    def _fuse_and_decode(self, anchor, event4, lstm):
        with torch.autocast(device_type=event4.device.type, enabled=False):
            aligned = self.align(anchor.float(), event4.float())
            fused = self.fusion(aligned, event4.float())
        hidden, cell = self.lstm(fused, lstm)
        # Keep the existing output refinement, without upsampling the state.
        feature4 = self.up4(torch.cat((hidden, event4), dim=1))
        feature8 = self.down8(feature4)
        feature16 = self.down16(feature8)
        feature32 = self.down32(feature16)
        return (feature4, feature8, feature16, feature32), (hidden, cell)

    @staticmethod
    def adapt_pretrained_weights(state_dict, prefix):
        """Move the old event downsampler to the stride-8 output branch."""
        old = prefix + "event_down."
        new = prefix + "down8."
        return {(new + key[len(old):] if key.startswith(old) else key): value
                for key, value in state_dict.items()}
