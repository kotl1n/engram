# Engram в llama.cpp

Движок Engram на базе llama.cpp. Работа идёт по этапам; каждый этап — патч поверх
llama.cpp (коммит в `BASE_COMMIT`), который можно собрать и проверить отдельно.

## Сборка

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout $(cat /path/to/engram/engine/llama.cpp/BASE_COMMIT)
git apply /path/to/engram/engine/llama.cpp/engram.patch
cmake -B build -DCMAKE_BUILD_TYPE=Release        # для NVIDIA: -DGGML_CUDA=ON
cmake --build build -j --target llama-engram llama-cli llama-bench
```

## Этап 1: окно Engram и постоянный KV-кэш (готов)

Новый тип окна `LLAMA_SWA_TYPE_ENGRAM`: токен видит `(window_chunks - 1)` предыдущих
и текущий чанк (по умолчанию `window_chunks = 2`) плюс первые `LLAMA_ENGRAM_SINKS`
токенов (sink-токены, на них опираются предобученные модели). Это та же маска, с
которой обучаются и дистиллируются модели Engram в PyTorch (`engram/qwen.py`), так
что при совместимых параметрах одни и те же веса и адаптеры подходят обоим движкам.

Кэш со скользящим окном в llama.cpp сам переиспользует ячейки, вышедшие из окна, поэтому
при отключённом `--swa-full` KV-кэш имеет постоянный размер:
`(window_chunks·chunk + sinks) · (unified ? n_seq_max : 1) + n_ubatch`, округлённо до
256 ячеек (и ограниченно `n_ctx`), на любой длине контекста.

Включение (через переменные окружения, работает с любым GGUF архитектуры Qwen2/Qwen2.5):

```bash
LLAMA_ENGRAM_CHUNK=128 LLAMA_ENGRAM_SINKS=4 LLAMA_ENGRAM_WINDOW_CHUNKS=2 ./build/bin/llama-cli -m Lin-1.1-Epsilon-Q8_0.gguf
```

Что затронуто: `llama-hparams.h` (тип окна, параметры на `llama_hparams` и маска),
`llama-kv-cache-iswa.cpp` / `llama-kv-cache.cpp` (место под sink-токены и передача
параметров Engram), `models/qwen2.cpp` (параметры Engram и граф с окном).

Ограничение этапа 1: память о том, что вышло из окна, ещё не подключена. Модель видит только
sinks и окно. Это нижний слой Engram, на который садятся этапы 2 и 3.

## Этап 2: слоты энграмм (готов)

```bash
python engine/llama.cpp/export_engram.py --model models/lin --adapter runs/lin_engram --out engram.bin
./build/bin/llama-engram -m Lin-1.1-Epsilon-Q8_0.gguf -a engram.bin -p "..." -n 256
```

Устройство:
- **Ядро** (`src/llama-engram.{h,cpp}`, `include/llama-engram.h`): потокобезопасный
  реестр состояний Engram (поддерживаются как привязка к контексту `llama_engram_ctx_*`,
  так и глобальный совместимый API) и вход графа. В `models/qwen2.cpp` слои
  `>= write_layer` пропускают латенты через адаптер слоя и свои замороженные
  `attn_norm`/`wk`/`wv`, ставят RoPE на виртуальную позицию и дописывают
  получившиеся K/V к окну (`build_attn_engram` в `llama-graph.cpp`). Маска получает
  столбцы с `log p` (или `0`) роутера; один вызов flash attention.
- **Драйвер** (`examples/engram/engram.cpp`, бинарник `llama-engram`): захватывает выход
  слоя `write_layer-1` через eval-callback (`F32`/`F16`/`BF16`), на хосте считает writer
  (пулинг чанка в M латентов) и роутер (top-k по сигнатурам), ведёт хранилище энграмм и
  перед каждым блоком подаёт выбранные слоты. Адаптеры лежат в отдельном буфере бэкенда;
  формат файла — `export_engram.py` (в заголовке передаются `chunk`, `sinks`, `slots`,
  `write_layer`, `top_k`, `route_every`, `d_sig`, `hidden_size`, `num_hidden_layers`,
  `rms_norm_eps`, `mem_offset`, `mem_bias`, `window_chunks`, `reread_k`).

Проверка (`verify_vs_pytorch.py`): один и тот же текст (1536 токенов, 12 чанков) через
PyTorch-эталон `engram/qwen.py` (`fp32`, `reread_k=0`) и через llama.cpp (`f32` GGUF,
zero-shot адаптер `engram_zs.bin`, `top_k=8`, `reread_k=0`):

| режим | NLL PyTorch | NLL llama.cpp | среднее \|Δ\| на токен |
|---|---|---|---|
| без памяти | 1.7899 | 1.7899 | 0.0011 |
| с памятью (zero-shot) | 1.7857 | 1.7858 | 0.0012 |

Остаток — квантование flash attention в `f16` (маска приводится к `GGML_TYPE_F16`, а
KV-кэш по умолчанию хранится в `f16`). Адаптеры, обученные `convert_hf.py distill`,
переносятся в движок при соблюдении ограничений этапа 2: `reread_k = 0`, `mem_bias` в
`{"logp", "zero"}`, `chunk % route_every == 0`, `mem_offset >= 0`, `window_chunks >= 2`.

Требования и ограничения интеграции:
- При использовании C API этапа 2 напрямую из стороннего кода (минуя `llama-engram`)
  необходимы flash attention (`LLAMA_FLASH_ATTN_TYPE_ENABLED`) и отключённый fused KV rows
  (`LLAMA_KV_ROWS_DISABLE=1`); батчи одного `llama_decode` не должны содержать более одной
  последовательности (`n_seqs_unq <= 1`) или пересекать границу `route_every`.
- Адаптеры в `llama-engram` лежат в CPU-буфере (на GPU будут копироваться каждый шаг —
  для CUDA их нужно разместить в буфере устройства); префилл идёт блоками по `route_every`
  токенов; перечитывания (`reread_k > 0`) пока нет и `llama-engram` отклоняет такие
  заголовки при загрузке.

## Этап 3: перечитывание (план)

Выбранный роутером чанк i пересчитывается самой моделью: декодируется последовательность
`[sinks, чанк i-1, чанк i]` на её настоящих позициях во втором (временном) потоке
последовательности, после чего ячейки чанка i копируются (`seq_cp`) в основной поток с
пометкой «закреплено». Маска окна не скрывает закреплённые ячейки, а ячейки чанка, который
перестал быть выбранным, освобождаются на следующей границе. Ячейки под это — `reread_k·C`
дополнительных мест в кэше: размер по-прежнему постоянный.

## Измерения

См. `RESULTS.md`, раздел «llama.cpp».
