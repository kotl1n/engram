from dataclasses import dataclass, asdict


@dataclass
class EngramConfig:
    # --- обычные параметры LM ---
    vocab_size: int = 256
    d_model: int = 512
    n_layer: int = 8
    n_head: int = 8
    mlp_mult: int = 4
    dropout: float = 0.0

    # --- режим работы с контекстом ---
    # 'engram' : локальное окно + извлекаемая память энграмм (наша архитектура)
    # 'local'  : только локальное окно (абляция: "что будет без памяти")
    # 'full'   : обычный трансформер с полным KV (бейзлайн)
    mode: str = "engram"

    # --- параметры памяти ---
    chunk: int = 64          # C: размер чанка; локальное окно = предыдущий чанк + текущий
    slots: int = 4           # M: сколько энграмм-векторов пишется на один чанк
    d_latent: int = 256      # размер энграммы (общий для всех слоёв!)
    d_sig: int = 64          # размер сигнатуры чанка (индекс, всегда в VRAM)
    write_layer: int = 3     # энграммы пишутся из выхода блока write_layer-1;
                             # блоки >= write_layer читают память
    top_k: int = 8           # сколько чанков подгружать на инференсе
    train_top_k: int = 0     # top-k на обучении (0 -> = top_k)
    # --- перечитывание (прототип 2) ---
    reread_k: int = 0        # сколько лучших чанков из top_k "перечитывать" по сырым токенам (0 = выкл)
    reader_layers: int = 2   # глубина Reader (двунаправленный, ширина d_latent)
    route_lag: int = 1       # 1: запрос к памяти считается в конце чанка j-1
    window_chunks: int = 2   # точное окно: столько последних чанков (включая текущий); >2 требует attn_impl="flex"
    attn_impl: str = "sdpa"  # "flex": окно — flex_attention с блочной маской, память — отдельно, слияние по logsumexp
    sel_gate: bool = False   # sel: сжатая ветка — отдельный softmax с гейтом sigmoid(Wx) по головам (как NSA)
    router_distill: float = 0.0  # вес KL(внимание-учитель || роутер) на обучении (mem_mode=kv)
    sel_k: int = 4           # kvsel: сколько чанков каждый токен добирает по q·mean(K) сверх выбора роутера
    mem_mode: str = "latent"  # "kv": точные K/V чанков, выбранных роутером; "sel": выбор по q·(средний K чанка)
                              # в каждом слое + сжатая ветка (как NSA); оба только с attn_impl="flex"
                             # 2: в конце j-2 -> загрузка с SSD полностью
                             #    перекрывается генерацией целого чанка

    def __post_init__(self):
        assert self.d_model % self.n_head == 0
        assert self.mode in ("engram", "local", "full")
        assert 1 <= self.write_layer < self.n_layer
        assert self.route_lag in (1, 2)
        assert self.reread_k <= self.top_k
        assert self.window_chunks >= 2
        assert self.mem_mode in ("latent", "kv", "sel", "kvsel")
        assert self.mem_mode == "latent" or self.attn_impl == "flex", "mem_mode=kv реализован только в attn_impl=flex"
        assert self.window_chunks == 2 or self.attn_impl == "flex" or self.mode == "full", \
            "window_chunks > 2 реализовано только в attn_impl=flex"
        if self.train_top_k <= 0:
            self.train_top_k = self.top_k

    @property
    def head_dim(self):
        return self.d_model // self.n_head

    def to_dict(self):
        return asdict(self)
