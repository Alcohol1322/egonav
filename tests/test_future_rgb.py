import io
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn

from flownav.data.vint_dataset import ViNT_Dataset
from flownav.models.nomad import NoMaD
from flownav.training.future_rgb import joint_loss, masked_rgb_l1


class FutureRGBTests(unittest.TestCase):
    def test_token_is_reusable_and_rgb_loss_reaches_memory(self):
        encoder = nn.Identity()
        encoder.num_rgb_features = 384
        model = NoMaD(encoder, nn.Identity(), rgb_horizon=3).eval()
        memory = torch.randn(2, 128, 384, requires_grad=True)

        with torch.no_grad():
            token = model("visual_token", memory_tokens=memory)
            self.assertEqual(token.shape, (2, 1, 384))
            frames = model("future_rgb", visual_token=token)
            self.assertEqual(frames.shape, (2, 3, 3, 64, 64))
            self.assertTrue(((frames >= 0) & (frames <= 1)).all())

        targets = [torch.zeros_like(frames), torch.ones_like(frames[:, :, :1], dtype=torch.bool)]
        flow = torch.tensor(1.0, requires_grad=True)
        total, rgb_loss, prediction = joint_loss(model, memory, flow, targets, 0.1)
        torch.testing.assert_close(prediction, frames)
        torch.testing.assert_close(total, flow + 0.1 * rgb_loss)
        total.backward()
        self.assertEqual(flow.grad.item(), 1.0)
        for x in (memory, model.visual_tokenizer.query, model.visual_decoder.time_embedding):
            self.assertTrue(x.grad.isfinite().all())
            self.assertGreater(x.grad.abs().sum().item(), 0)

    def test_masked_l1_ignores_padding_and_averages_steps_and_channels(self):
        target = torch.zeros(1, 2, 3, 1, 2)
        valid = torch.tensor([True, False]).expand(1, 2, 1, 1, 2)
        pred = torch.ones_like(target)
        pred[:, 0, :, :, 0] = 0
        self.assertEqual(masked_rgb_l1(pred, target, valid).item(), 0.5)
        self.assertEqual(masked_rgb_l1(pred, target, torch.zeros_like(valid)).item(), 0)

    def test_flow_only_has_no_extra_parameters_or_loss(self):
        model = NoMaD(nn.Identity(), nn.Identity())
        self.assertEqual(len(model.state_dict()), 0)
        flow = torch.tensor(1.0)
        self.assertEqual(joint_loss(model, None, flow, [], None), (flow, None, None))

    @patch.object(ViNT_Dataset, "_build_caches")
    def test_future_frames_match_waypoints_with_stride_two(self, _):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "traj_names.txt").write_text("walk\n")
            (root / "walk").mkdir()
            pose = {
                "position": np.arange(9)[:, None] * np.array([1.0, 0, 0]),
                "rotation_6d": np.tile([1.0, 0, 0, 0, 1, 0], (9, 1)),
            }
            (root / "walk" / "traj_data.pkl").write_bytes(pickle.dumps(pose))
            dataset = ViNT_Dataset(
                tmp, tmp, "egonav", image_size=(8, 8), waypoint_spacing=2,
                min_dist_cat=0, max_dist_cat=20, min_action_distance=3, max_action_distance=20,
                len_traj_pred=3, learn_angle=True, context_size=1, normalize=False,
            )
            self.assertEqual(len(dataset), 1)

            def image_bytes(name, time, data_type):
                stream = io.BytesIO()
                image = Image.new("RGB", (8, 4), (time, 0, 0)) if data_type == "rgb" else Image.new("L", (8, 8))
                image.save(stream, format="PNG")
                stream.seek(0)
                return stream

            with patch.object(dataset, "_image_bytes", side_effect=image_bytes) as read:
                self.assertEqual(len(dataset[0]), 5)
                self.assertTrue(all(call.args[1] <= 2 for call in read.call_args_list))
                dataset.future_rgb_size = (8, 8)
                obs, _, _, actions, _, rgb, mask = dataset[0]

            # Current frame 2, future frames 4, 6, 8. All poses are relative to frame 2.
            torch.testing.assert_close(obs[:, 0, 3, 0] * 255, torch.tensor([0.0, 2.0]))
            torch.testing.assert_close(actions[:, 0], torch.tensor([2.0, 4.0, 6.0]))
            torch.testing.assert_close(rgb[:, 0, 3, 0] * 255, actions[:, 0] + 2)
            self.assertTrue(mask[:, :, 2:6].all())
            self.assertEqual(mask.sum().item(), 3 * 8 * 4)


if __name__ == "__main__":
    unittest.main()
