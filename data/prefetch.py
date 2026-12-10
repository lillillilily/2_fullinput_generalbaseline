"""Bounded, ordered CPU decoding; never cache learned tensors or touch RNG."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor


class OrderedPrefetch:
    """Decode a fixed filename plan on one worker, retaining its exact order.

    At most ``capacity`` futures are queued, plus the sample returned to the
    caller. The owner must close this reader, including on interrupted epochs.
    No GPU work, pinning, sample selection or random transforms run here.
    """

    def __init__(self, dataset, filenames, capacity):
        if capacity < 1:
            raise ValueError("Prefetch capacity must be positive")
        self._dataset = dataset
        self._source = iter(filenames)
        self._pending = deque()
        self._closed = False
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="sharp-decode"
        )
        try:
            for _ in range(capacity):
                self._submit()
        except BaseException:
            self.close()
            raise

    def _submit(self):
        name = next(self._source, None)
        if name is not None:
            self._pending.append(
                (name, self._executor.submit(self._dataset.__getitem__, name))
            )

    def take(self, filename):
        if self._closed:
            raise RuntimeError("Prefetch reader is closed")
        if not self._pending or self._pending[0][0] != filename:
            raise ValueError("Prefetch filename differs from the sample plan")
        _, future = self._pending.popleft()
        sample = future.result()
        self._submit()
        return sample

    def close(self):
        if not self._closed:
            self._closed = True
            for _, future in self._pending:
                future.cancel()
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._pending.clear()
