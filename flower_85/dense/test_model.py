import unittest

import torch

from .model import build


class DenseNetTests(unittest.TestCase):
    @torch.inference_mode()
    def test_round2_heads_on_cpu(self):
        x = torch.linspace(-1, 1, 3 * 112 * 112).reshape(1, 3, 112, 112)
        net = build(seed=43).eval()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 7_005_833)
        self.assertEqual(net.backbone.features(x).shape, (1, 1024, 7, 7))
        features = net.extract_features(x)
        self.assertEqual(features.shape, (1, 1024))
        logits, aux = net(x, return_aux=True)
        self.assertEqual(logits.shape, (1, 30))
        self.assertEqual(logits.dtype, torch.float32)
        self.assertTrue(torch.isfinite(logits).all())
        torch.testing.assert_close(net(x), logits, atol=0, rtol=0)
        torch.testing.assert_close(net.backbone.classifier(features), logits)
        expected = {"object_type": 6, "arrangement_type": 2, "difficulty": 3}
        self.assertEqual(list(aux), list(expected))
        for key, width in expected.items():
            self.assertEqual(aux[key].shape, (1, width))
            torch.testing.assert_close(net.aux_heads[key](features), aux[key])

    def test_seed_reproduces_custom_stem_and_last_head(self):
        net = build()
        stem = net.backbone.features.conv0[0].weight.detach().clone()
        head = net.aux_heads["difficulty"].weight.detach().clone()
        del net
        repeat = build(seed=43)
        self.assertTrue(torch.equal(stem, repeat.backbone.features.conv0[0].weight))
        self.assertTrue(torch.equal(head, repeat.aux_heads["difficulty"].weight))


if __name__ == "__main__":
    unittest.main()
