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
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor


class EngramStore:
    def __init__(self, B, slots, d_latent, d_sig, device, backend="device",
                 path=None, capacity_chunks=1 << 16, dtype=torch.float16, chunk=0):
        self.B, self.M, self.dl = B, slots, d_latent
        self.device, self.backend, self.dtype = device, backend, dtype
        self.n = 0
        self.cap = capacity_chunks
        self.sig = torch.zeros(B, capacity_chunks, d_sig, device=device, dtype=torch.float32)
        shape = (B, capacity_chunks, slots, d_latent)
        if backend == "device":
            self.lat = torch.zeros(shape, device=device, dtype=dtype)
        elif backend == "cpu":
            self.lat = torch.zeros(shape, dtype=dtype, pin_memory=torch.cuda.is_available())
        elif backend == "disk":
            assert path is not None
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            # sparse-файл: место на диске занимается только записанными чанками
            self.lat = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=shape)
            self.path = path
        else:
            raise ValueError(backend)
        # сырые id токенов чанков — для перечитывания (2 байта/токен)
        self.C = chunk
        if chunk:
            ishape = (B, capacity_chunks, chunk)
            if backend == "disk":
                self.ids = np.lib.format.open_memmap(path + ".ids.npy", mode="w+", dtype=np.uint16, shape=ishape)
            else:
                self.ids = np.zeros(ishape, dtype=np.uint16)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.bytes_written = 0
        self.bytes_read = 0

    def append(self, lat, sig, ids=None):
        """lat [B,M,dl], sig [B,ds], ids [B,C] (если включено перечитывание)"""
        assert self.n < self.cap, "увеличьте capacity_chunks"
        i = self.n
        self.sig[:, i] = sig.float()
        if self.backend == "disk":
            self.lat[:, i] = lat.detach().to("cpu", torch.float16).numpy()
        else:
            self.lat[:, i] = lat.detach().to(self.lat.device, self.dtype)
        if ids is not None:
            self.ids[:, i] = ids.cpu().numpy().astype(np.uint16)
            self.bytes_written += ids.numel() * 2
        self.n += 1
        self.bytes_written += lat.numel() * 2

    def signatures(self):
        return self.sig[:, : self.n]

    def _gather(self, idx_cpu):
        # idx_cpu [B,k] int64 (numpy)
        if self.backend == "disk":
            out = np.stack([self.lat[b, np.sort(idx_cpu[b])] for b in range(self.B)])
            # вернуть в исходном порядке
            order = np.argsort(np.argsort(idx_cpu, axis=1), axis=1)
            out = np.take_along_axis(out, order[..., None, None], axis=1)
            t = torch.from_numpy(out)
            if torch.cuda.is_available():
                t = t.pin_memory()
        else:
            ii = torch.from_numpy(idx_cpu).to(self.lat.device)
            t = torch.gather(self.lat, 1, ii[..., None, None].expand(-1, -1, self.M, self.dl))
        self.bytes_read += t.numel() * 2
        return t.to(self.device, non_blocking=True)

    def _gather_ids(self, idx_cpu):
        out = np.stack([self.ids[b, idx_cpu[b]] for b in range(self.B)]).astype(np.int64)
        self.bytes_read += out.size * 2
        return torch.from_numpy(out).to(self.device, non_blocking=True)

    def _fetch(self, idx_cpu, r):
        lat = self._gather(idx_cpu)
        ids = self._gather_ids(idx_cpu[:, :r]) if r > 0 else None
        return lat, ids

    def fetch_async(self, idx, r=0):
        """idx [B,k] -> Future[(латенты [B,k,M,dl], id токенов первых r чанков [B,r,C] или None)]"""
        idx_cpu = idx.clamp_min(0).cpu().numpy()
        if self.backend == "device":
            # синхронно: это просто gather в VRAM
            class _Done:
                def __init__(s, v): s.v = v
                def result(s): return s.v
            return _Done(self._fetch(idx_cpu, r))
        return self.pool.submit(self._fetch, idx_cpu, r)

    def resident_bytes(self):
        """Сколько памяти держится на устройстве (VRAM)."""
        b = self.sig[:, : self.n].numel() * 4
        if self.backend == "device":
            b += self.lat[:, : self.n].numel() * 2
        return b

    def stored_bytes(self):
        return self.B * self.n * (self.M * self.dl + self.C) * 2
