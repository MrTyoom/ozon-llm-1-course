# Семинар по теме "Эффективный инференс LLM"

Семинар про [vLLM](https://github.com/vllm-project/vllm) — самый популярный движок инференса LLM. Разбираем ручки запуска (память, батчи, ускорение) и меряем, что они дают на практике: запускаем одну и ту же модель `Qwen/Qwen3.8-27B-FP8` в базовой и оптимизированной конфигурациях и сравниваем бенчмарки.

Материалы семинара — в `presa.pptx` (слайды + заметки спикера).

## Структура

```text
code/
├── plain_qwen/docker-compose.yaml      # запуск vLLM "как есть", без оптимизаций (порт 8111)
├── optimized_qwen/docker-compose.yaml  # запуск с оптимизациями (порт 8112)
├── test/
│   ├── send_requests.py                # клиент нагрузки: шлёт запросы на OpenAI-совместимый
│   │                                   # endpoint и показывает метрики vLLM из /metrics
│   ├── run.sh                          # прогон всех сценариев бенчмарка
│   └── datasets/                       # датасеты GPQA (main, stack1, stack4, stack16)
└── test_results/                       # логи прогонов: plain.log, optimized.log
```

## Запуск серверов

Нужна NVIDIA GPU и Docker. Все модели на семинаре поднимались на одной H100 80GB.

Сначала скачайте веса модели — по умолчанию в `~/.cache/huggingface`:

```bash
hf download Qwen/Qwen3.8-27B-FP8
```

Затем поднимайте контейнеры:

```bash
# базовый запуск -> http://localhost:8111
cd code/plain_qwen && docker compose up

# оптимизированный запуск -> http://localhost:8112
cd code/optimized_qwen && docker compose up
```

Переменная `HF_HUB_OFFLINE=1` в конфигах нужна, чтобы контейнер не попытался скачать модель с нуля, если её не скачали заранее, — это слишком долго. Кэш с хоста примонтирован в контейнер (`~/.cache/huggingface` → `/root/hf_home`), так что при заранее скачанных весах всё стартует офлайн.

В оптимизированной конфигурации добавлены:

- `--kv-cache-dtype fp8` — KV-кэш в 1 байт вместо 2, вдвое больше запросов в той же памяти;
- `--enable-prefix-caching` — общий префикс промптов считается один раз;
- `--max-model-len 32000` — контекст урезан до реального сценария, освобождается место под батч;
- `--max-num-seqs 256` — лимит батча;
- `--speculative-config '{"method":"qwen3_5_mtp", ...}'` — спекулятивный декодинг на встроенной MTP-головке Qwen (3 токена).

## Бенчмарк

Зависимости (`httpx`, `tqdm`) ставятся через [uv](https://docs.astral.sh/uv/) на лету:

```bash
cd code/test

# все сценарии одним заходом: stack16 (профиль префилла) и main (профиль декода),
# по 1 и 32 параллельных запроса; вывод дублируется в лог
./run.sh http://localhost:8111 ../test_results/plain.log
./run.sh http://localhost:8112 ../test_results/optimized.log

# или вручную один прогон
uv run send_requests.py --endpoint http://localhost:8112 \
    --reasoning-effort low -j 32 datasets/gpqa_main.jsonl
```

`gpqa_stack16.jsonl` — вопросы GPQA, "настэкованные" по 16 в один промпт: профиль длинного префилла (генерация 1 токена). `gpqa_main.jsonl` — обычные короткие вопросы с развёрнутой генерацией: профиль декода.

## Результаты

Полные логи в `code/test_results/`. Все прогоны сделаны на H100 80GB. Ключевые цифры:

| Сценарий | plain | optimized | Ускорение |
|---|---|---|---|
| stack16, jobs=1 (профиль префилла) | 281 с, 5462 prompt tok/s | 100 с, 15264 prompt tok/s | ~2.8x |
| stack16, jobs=32 | 235 с, 6514 prompt tok/s | 87 с, 17603 prompt tok/s | ~2.7x |
| main, jobs=1 | 312 с, 57 gen tok/s | 98 с, 181 gen tok/s | ~3.2x |
| main, jobs=32 | 283 с, 563 gen tok/s | 125 с, 1517 gen tok/s | ~2.7x |

- Средний TTFT на jobs=32 (stack16): **16.3 с → 6.0 с**.
- Спекулятивный декодинг поднимает генерацию на jobs=32 (main): **563 → 1517 gen tok/s**.

Примечание: прогоны plain-конфигурации на `gpqa_main.jsonl` были прерваны (Ctrl+C), поэтому их абсолютное время чуть занижено относительно полного прогона; сравнение по throughput при этом корректно.
