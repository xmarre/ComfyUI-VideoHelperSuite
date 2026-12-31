import hashlib
import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

# Loaded by path, the package itself needs ComfyUI
_PATH = Path(__file__).parents[1] / "videohelpersuite" / "raw_frames.py"
_SPEC = importlib.util.spec_from_file_location("vhs_raw_frames", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
RawFrameConverter = _MODULE.RawFrameConverter


def reference(image, bits):
    peak = 2 ** bits - 1
    dtype = np.uint8 if bits == 8 else np.uint16
    return np.clip(image.numpy() * peak + 0.5, 0, peak).astype(dtype).tobytes()


class RawFrameConverterTests(unittest.TestCase):
    def assert_matches(self, images):
        for bits in (8, 16):
            convert = RawFrameConverter(bits)
            for image in images:
                self.assertEqual(bytes(convert(image)), reference(image, bits))

    def test_random_and_out_of_range_values(self):
        torch.manual_seed(0)
        for channels in (3, 4):
            self.assert_matches(torch.rand(3, 66, 130, channels) * 1.5 - 0.25)

    def test_values_next_to_rounding_boundaries(self):
        for peak in (255, 65535):
            edges = ((np.arange(peak + 1) - 0.5) / peak).astype(np.float32)
            values = np.concatenate([
                np.nextafter(edges, np.float32(-1)), edges, np.nextafter(edges, np.float32(2)),
                np.array([np.inf, -np.inf, -0.0], dtype=np.float32),
            ])
            self.assert_matches([torch.from_numpy(values).view(1, -1, 3)])

    def test_strided_views(self):
        torch.manual_seed(1)
        planar = torch.rand(3, 4, 34, 50)
        self.assert_matches(planar.movedim(0, -1))
        self.assert_matches(torch.rand(2, 34, 50, 4)[..., :3])
        self.assert_matches(torch.rand(1, 34, 50, 3).expand(2, -1, -1, -1))

    def test_other_dtypes_and_changed_shapes(self):
        torch.manual_seed(2)
        self.assert_matches([
            torch.rand(16, 24, 3), torch.rand(24, 16, 3),
            torch.rand(16, 24, 3).double(), torch.rand(16, 24, 3),
        ])
        # 65535 doesn't fit in float16
        half = torch.rand(16, 24, 3).half()
        self.assertEqual(bytes(RawFrameConverter(8)(half)), reference(half, 8))

    def test_input_is_not_modified(self):
        image = torch.rand(16, 24, 3)
        before = image.clone()
        for bits in (8, 16):
            RawFrameConverter(bits)(image)
        self.assertTrue(torch.equal(image, before))

    def test_frames_reuse_one_buffer(self):
        for bits in (8, 16):
            convert = RawFrameConverter(bits)
            first = np.frombuffer(convert(torch.rand(16, 24, 3)), dtype=np.uint8)
            second = np.frombuffer(convert(torch.rand(16, 24, 3)), dtype=np.uint8)
            self.assertTrue(np.shares_memory(first, second))

    def test_piped_frames_arrive_unchanged(self):
        images = torch.rand(4, 256, 256, 3)
        for bits in (8, 16):
            expected = b"".join(reference(image, bits) for image in images)
            convert = RawFrameConverter(bits)
            with subprocess.Popen(
                [sys.executable, "-c",
                 "import hashlib,sys;print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            ) as proc:
                for image in images:
                    proc.stdin.write(convert(image))
                digest = proc.communicate()[0].decode().strip()
            self.assertEqual(digest, hashlib.sha256(expected).hexdigest())


if __name__ == "__main__":
    unittest.main()
