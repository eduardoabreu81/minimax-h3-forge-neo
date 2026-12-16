"""The noise of a still image's edit (native/edit_noise.py): shuffled by its pictures, whatever Forge runs it."""

import math
import unittest

try:
    import torch
except ImportError:
    torch = None

VIDEO = (1, 24, 1, 6, 8)


@unittest.skipIf(torch is None, "needs torch")
class EditNoiseTests(unittest.TestCase):
    def setUp(self):
        from forge_h3.native import edit_noise
        self.module = edit_noise
        self.noise = torch.randn(VIDEO, generator=torch.Generator().manual_seed(1))

    def test_the_key_follows_the_pictures(self):
        a, b = torch.zeros(1, 4, 6, 3), torch.full((1, 4, 6, 3), 0.5)
        key = self.module.pictures_key
        self.assertEqual((key(None), key([])), (0, 0))
        self.assertEqual(key([a]), key([a.clone()]))
        # another picture, order, count or shape of the same pixels is another edit
        self.assertEqual(len({key([a]), key([b]), key([a, b]), key([b, a]), key([torch.zeros(1, 6, 4, 3)])}), 5)

    def test_positions_move_with_their_channels(self):
        moved = self.module.shuffle(self.noise, 7, VIDEO)
        self.assertEqual(moved.shape, self.noise.shape)
        before = {tuple(column.tolist()) for column in self.noise.flatten(-2)[0, :, 0].T}
        after = {tuple(column.tolist()) for column in moved.flatten(-2)[0, :, 0].T}
        self.assertEqual(before, after)
        self.assertLess(float((moved == self.noise).float().mean()), 0.2)
        torch.testing.assert_close(moved, self.module.shuffle(self.noise, 7, VIDEO), rtol=0, atol=0)
        self.assertFalse(torch.equal(moved, self.module.shuffle(self.noise, 8, VIDEO)))

    def test_no_key_hands_back_the_very_noise(self):
        self.assertIs(self.module.shuffle(self.noise, 0, VIDEO), self.noise)

    def test_the_packed_latent_keeps_its_sound(self):
        sound = torch.randn(1, 1, 1, 128)
        packed = torch.cat([self.noise.reshape(1, 1, 1, -1), sound], dim=-1)
        moved = self.module.shuffle(packed, 7, VIDEO)
        size = math.prod(VIDEO[1:])
        torch.testing.assert_close(moved[..., :size].reshape(VIDEO), self.module.shuffle(self.noise, 7, VIDEO), rtol=0, atol=0)
        torch.testing.assert_close(moved[..., size:], sound, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            self.module.shuffle(packed[..., :100], 7, VIDEO)

    def test_every_draw_of_an_edit_is_shuffled(self):
        class RNG:
            shape = (1, 1, 5)

            def __init__(self):
                self.drawn = []

            def next(self):
                self.drawn.append(torch.randn(1, 1, 1, math.prod(VIDEO[1:])))
                return self.drawn[-1]

        rng = RNG()
        edit = self.module.ShuffledRNG(rng, 7, VIDEO)
        self.assertEqual(edit.shape, rng.shape)
        for n in range(3):
            torch.testing.assert_close(edit.next(), self.module.shuffle(rng.drawn[n], 7, VIDEO), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
