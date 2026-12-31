"""Conversion of image tensors to the raw frames that are piped to ffmpeg."""
import numpy as np

# Rows per step, so that the intermediate values stay in the CPU cache
BLOCK_ROWS = 64


class RawFrameConverter:
    """Converts [H, W, C] images in 0..1 to packed 8 or 16 bit frames.

    Frames of one shape and dtype go through buffers that are reused, so a
    frame doesn't allocate and page in several temporaries of its own size. The
    conversion stays on the calling thread, the encoder needs the other cores.

    The result is a view of the output buffer: it is valid until the next call,
    and a caller that keeps more than one frame has to copy it.
    """

    def __init__(self, bits):
        self.max_value = 2 ** bits - 1
        self.dtype = {8: np.uint8, 16: np.uint16}[bits]
        self._scaled = None
        self._packed = None

    def __call__(self, image):
        image = image.cpu().numpy()
        if self._packed is None or self._packed.shape != image.shape or self._scaled.dtype != image.dtype:
            self._scaled = np.empty((min(BLOCK_ROWS, image.shape[0]), *image.shape[1:]), dtype=image.dtype)
            self._packed = np.empty(image.shape, dtype=self.dtype)

        for start in range(0, image.shape[0], BLOCK_ROWS):
            rows = image[start:start + BLOCK_ROWS]
            scaled = self._scaled[:rows.shape[0]]
            np.multiply(rows, self.max_value, out=scaled)
            np.add(scaled, 0.5, out=scaled)
            np.clip(scaled, 0, self.max_value, out=scaled)
            np.copyto(self._packed[start:start + BLOCK_ROWS], scaled, casting="unsafe")
        return memoryview(self._packed).cast("B")
