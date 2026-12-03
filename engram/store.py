"""
Хранилище энграмм.

В VRAM живут только сигнатуры (d_sig на чанк, ~2 байта на токен контекста).
Сами энграммы (M x d_latent на чанк) лежат в одном из бэкендов:
  - 'device' : на GPU (если всё равно влезает — а влезает до миллионов токенов)
  - 'cpu'    : в pinned RAM
  - 'disk'   : в append-only файле (np.memmap) на SSD
Чтение — пакетное: top-k чанков раз в C токенов, в фоновом потоке.
"""
import os
import threading
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor


class _DoneFuture:
    def __init__(self, val):
        self._val = val

    def result(self):
        return self._val


class _TransferFuture:
    def __init__(self, fut, device):
        self._fut = fut
        self._device = device

    def result(self):
        lat, ids = self._fut.result()
        lat = lat.to(self._device, non_blocking=True)
        if ids is not None:
            ids = ids.to(self._device, non_blocking=True)
        return lat, ids


class EngramStore:
    def __init__(self, B, slots, d_latent, d_sig, device, backend="device",
                 path=None, capacity_chunks=1 << 16, dtype=torch.float16, chunk=0, vocab_size=65536):
        self.B, self.M, self.dl = B, slots, d_latent
        self.device, self.backend, self.dtype = device, backend, dtype
        self.vocab_size = vocab_size
        self.n = 0
        self.cap = capacity_chunks
        self._closed = False
        self._lock = threading.Lock()
        self.lat_bytes = torch.empty((), dtype=dtype).element_size()
        self.id_dtype = np.uint32 if vocab_size > 65536 else np.uint16
        self.id_bytes = np.dtype(self.id_dtype).itemsize
        self.sig = torch.zeros(B, capacity_chunks, d_sig, device=device, dtype=torch.float32)
        shape = (B, capacity_chunks, slots, d_latent)
        if backend == "device":
            self.lat = torch.zeros(shape, device=device, dtype=dtype)
        elif backend == "cpu":
            self.lat = torch.zeros(shape, dtype=dtype, pin_memory=torch.cuda.is_available())
        elif backend == "disk":
            assert path is not None
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            if dtype == torch.float16:
                np_lat_dtype = np.float16
            elif dtype == torch.bfloat16:
                np_lat_dtype = np.int16
            elif dtype == torch.float32:
                np_lat_dtype = np.float32
            else:
                raise ValueError(f"Unsupported dtype for disk backend: {dtype}")
            # sparse-файл: место на диске занимается только записанными чанками
            self.lat = np.lib.format.open_memmap(path, mode="w+", dtype=np_lat_dtype, shape=shape)
            self.path = path
        else:
            raise ValueError(backend)
        # сырые id токенов чанков — для перечитывания (2 или 4 байта/токен)
        self.C = chunk
        self.ids = None
        if chunk:
            ishape = (B, capacity_chunks, chunk)
            if backend == "disk":
                self.ids = np.lib.format.open_memmap(path + ".ids.npy", mode="w+", dtype=self.id_dtype, shape=ishape)
            else:
                self.ids = np.zeros(ishape, dtype=self.id_dtype)
        self.pool = ThreadPoolExecutor(max_workers=1) if backend != "device" else None
        self.bytes_written = 0
        self.bytes_read = 0

    def append(self, lat, sig, ids=None):
        """lat [B,M,dl], sig [B,ds], ids [B,C] (если включено перечитывание)"""
        assert self.n < self.cap, "увеличьте capacity_chunks"
        i = self.n
        self.sig[:, i] = sig.float()
        if self.backend == "disk":
            lat_cpu = lat.detach().to("cpu", self.dtype)
            self.lat[:, i] = (lat_cpu.view(torch.int16) if self.dtype == torch.bfloat16 else lat_cpu).numpy()
        else:
            self.lat[:, i] = lat.detach().to(self.lat.device, self.dtype)
        written = lat.numel() * self.lat_bytes
        if ids is not None:
            ids_cpu = ids.detach().cpu()
            if ids_cpu.numel() and (int(ids_cpu.min()) < 0 or int(ids_cpu.max()) >= self.vocab_size):
                raise ValueError(f"Token ID out of range [0, {self.vocab_size})")
            self.ids[:, i] = ids_cpu.numpy().astype(self.id_dtype)
            written += ids.numel() * self.id_bytes
        self.n += 1
        with self._lock:
            self.bytes_written += written

    def signatures(self):
        return self.sig[:, : self.n]

    def _gather_cpu(self, idx_cpu):
        # idx_cpu [B,k] int64 (numpy); выполняется в фоновом потоке на CPU
        if self.backend == "disk":
            out = np.stack([self.lat[b, np.sort(idx_cpu[b])] for b in range(self.B)])
            # вернуть в исходном порядке
            order = np.argsort(np.argsort(idx_cpu, axis=1, kind="stable"), axis=1)
            out = np.take_along_axis(out, order[..., None, None], axis=1)
            t = torch.from_numpy(out)
            if self.dtype == torch.bfloat16:
                t = t.view(torch.bfloat16)
        else:
            ii = torch.from_numpy(idx_cpu)
            t = torch.gather(self.lat, 1, ii[..., None, None].expand(-1, -1, self.M, self.dl))
        if torch.cuda.is_available() and not t.is_pinned():
            t = t.pin_memory()
        return t, t.numel() * self.lat_bytes

    def _gather_ids_cpu(self, idx_cpu):
        out = np.stack([self.ids[b, idx_cpu[b]] for b in range(self.B)]).astype(np.int64)
        t = torch.from_numpy(out)
        if torch.cuda.is_available():
            t = t.pin_memory()
        return t, out.size * self.id_bytes

    def _fetch_staged(self, idx_cpu, r):
        lat, n_lat = self._gather_cpu(idx_cpu)
        ids, n_ids = self._gather_ids_cpu(idx_cpu[:, :r]) if r > 0 else (None, 0)
        with self._lock:
            self.bytes_read += n_lat + n_ids
        return lat, ids

    def fetch_async(self, idx, r=0):
        """idx [B,k] -> Future[(латенты [B,k,M,dl], id токенов первых r чанков [B,r,C] или None)]"""
        idx_cpu = idx.clamp_min(0).cpu().numpy()
        if self.backend == "device":
            ii = torch.from_numpy(idx_cpu).to(self.lat.device)
            lat = torch.gather(self.lat, 1, ii[..., None, None].expand(-1, -1, self.M, self.dl))
            n_read = lat.numel() * self.lat_bytes
            ids = None
            if r > 0:
                ids_cpu, n_ids = self._gather_ids_cpu(idx_cpu[:, :r])
                ids = ids_cpu.to(self.device, non_blocking=True)
                n_read += n_ids
            with self._lock:
                self.bytes_read += n_read
            return _DoneFuture((lat, ids))
        return _TransferFuture(self.pool.submit(self._fetch_staged, idx_cpu, r), self.device)

    def resident_bytes(self):
        """Сколько памяти держится на устройстве (VRAM)."""
        b = self.sig[:, : self.n].numel() * self.sig.element_size()
        if self.backend == "device" and self.lat is not None:
            b += self.lat[:, : self.n].numel() * self.lat_bytes
        return b

    def stored_bytes(self):
        return self.B * self.n * (self.M * self.dl * self.lat_bytes + (self.C * self.id_bytes if self.C else 0))

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            self.pool = None
        for attr in ("lat", "ids"):
            arr = getattr(self, attr, None)
            if isinstance(arr, np.memmap) and getattr(arr, "_mmap", None) is not None:
                arr._mmap.close()
            setattr(self, attr, None)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
