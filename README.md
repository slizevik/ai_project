# ai_project

Проект создан на основе шаблона [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/).

## Установка и запуск

Для управления окружением и зависимостями используется [uv](https://docs.astral.sh/uv/).
Для команды `make` в Windows используйте WSL, как указано в задании.

```bash
make setup
make check
```

`make setup` устанавливает зафиксированные в `uv.lock` пакеты и включает Git-хуки.
`make check` проверяет стиль и типы и не изменяет файлы.
Файл `.env` создаётся из `.env.example` один раз; при продолжении работы
сохраните существующие настройки S3 и пароль PostgreSQL.

Доступны также команды напрямую:

```bash
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
```

Чтобы создать новый проект по тому же шаблону, установите CLI изолированно:

```bash
uv tool install cookiecutter-data-science
ccds
```

## Структура проекта

```text
├── ai_project/       <- Pipeline, обучение, экспорт, HTTP API и проверки
├── configs/          <- YAML экспериментов/serving и шаблон Triton
├── data/             <- Данные: raw, interim, processed и external
├── docs/             <- Документация и инструкция запуска HW4
├── docker-compose.yml <- RustFS, PostgreSQL, MLflow, Triton и API
├── Dockerfile.serving <- Зафиксированное окружение HTTP-обёртки
├── models/           <- Обученные модели
├── notebooks/        <- Jupyter notebooks
├── references/       <- Справочные материалы
├── reports/          <- Эталон test, HTTP-проверка и нагрузочные замеры
├── Makefile          <- Установка, данные, эксперименты и serving
├── pyproject.toml    <- Зависимости и настройки Ruff/mypy
└── uv.lock           <- Зафиксированное окружение
```
## Данные

Проект использует CIFAR-10 — официальный Python-архив с сайта [CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html). Датасет содержит 60 000 цветных изображений 32×32 в 10 классах: 50 000 исходных train и 10 000 test. Pipeline выделяет из train 45 000 изображений для обучения и 5 000 для валидации. Изображения сохраняются в PNG, а pickle-конвертация выполняется только из официального raw-архива.

### Запуск с нуля

Для запуска нужен Docker и `uv`. В Windows команды `make` запускаются из WSL.

```bash
make setup
if [ ! -f .env ]; then
  cp .env.example .env
fi
make s3-up
make ingest
make data
```

RustFS доступен по адресу `http://localhost:9000`, а его web-консоль — по адресу `http://localhost:9001`. Bucket создаётся автоматически init-контейнером. Данные хранятся в именованном Docker volume и переживают `docker compose down`.

`make ingest` загружает официальный архив в S3 как неизменяемый объект:

```text
raw/cifar-10-python.tar.gz
```

Повторный запуск не скачивает архив и не перезаписывает существующий объект.

`make data` скачивает raw-объект локально, конвертирует CIFAR-10, создаёт фиксированное stratified train/val-разбиение, считает статистики только по train и публикует результат в:

```text
processed/cifar10/v1/
├── images/              # 60 000 PNG-файлов
├── annotations/
│   ├── train.json
│   ├── val.json
│   └── test.json
├── stats.json
└── manifest.json
```

По умолчанию используется `validation_size=5000` и `seed=42`. Для отдельных шагов доступны CLI-модули:

```bash
uv run python -m ai_project.download_raw
uv run python -m ai_project.convert
uv run python -m ai_project.split --validation-size 5000 --seed 42
uv run python -m ai_project.stats
uv run python -m ai_project.upload_processed --version v1
```

Существующая processed-версия не перезаписывается. Для нового разбиения укажите другой seed или размер validation и новую версию.

## Эксперименты

Для трекинга используется локальный MLflow. PostgreSQL хранит метаданные запусков, RustFS хранит артефакты MLflow в bucket `mlflow`, а training-контейнер подключён к той же Docker-сети. Интерфейс MLflow доступен по адресу [http://localhost:5000](http://localhost:5000).

### Запуск инфраструктуры

```bash
if [ ! -f .env ]; then
  cp .env.example .env
fi
make infra-up
```

`make infra-up` собирает training-образ и запускает RustFS, PostgreSQL, init-контейнер bucket и MLflow. Credentials и настройки S3 берутся из `.env`.

### Baseline

Baseline — линейный классификатор над flattened RGB-пикселями. Для отдельного запуска используйте индекс `0`:

```bash
docker compose --profile training run --rm \
  -e CONFIG=configs/grid.yaml \
  -e GRID_INDEX=0 training
```

Конфигурация baseline находится в `configs/baseline.yaml`.

### Grid

Сетка задаётся в `configs/grid.yaml` и содержит 6 комбинаций:

```yaml
grid:
  train.lr: [0.0003, 0.001, 0.003]
  train.batch_size: [64, 128]
```

Полный запуск выполняет baseline и каждую комбинацию в отдельном одноразовом контейнере:

```bash
make experiments CONFIG=configs/grid.yaml
```

Для другого набора параметров достаточно изменить YAML-конфиг. Код обучения менять не нужно. Каждый запуск получает собственное имя и записывается в MLflow.

### Модели в S3

После запуска артефакты модели сохраняются в S3:

```text
models/<experiment_name>/<run_name>/
├── model.pt
├── config.yaml
├── metrics.json
└── confusion_matrix.png
```

`metrics.json` содержит лучшую эпоху, validation-метрики, test-метрики, seed, версию данных и git commit. Существующий run не перезаписывается; для явной замены требуется флаг `--allow-overwrite`.

### Выбор конфигурации и результаты

Test используется только для итогового замера уже выбранной модели. Конфигурация выбирается исключительно по минимальному `val_loss`; test-метрики не участвуют в выборе.

Результаты приведены по сохранённым `metrics.json`. Для шести CNN-запусков статус `FINISHED` и соответствие run ID гиперпараметрам проверены через MLflow. Accuracy и macro-F1 указаны в долях от 0 до 1; значения округлены.

| Запуск | Модель | Learning rate | Batch size | Лучшая эпоха | Val loss | Val accuracy | Val macro-F1 | Test loss | Test accuracy | Test macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | linear | 0.001 | 128 | 3 | 1.915676 | 0.3546 | 0.347653 | 1.912713 | 0.3478 | 0.339102 |
| grid-1 | simple_cnn | 0.0003 | 64 | 5 | 1.882206 | 0.3182 | 0.285194 | 1.853700 | 0.3216 | 0.289833 |
| grid-2 | simple_cnn | 0.0003 | 128 | 5 | 1.962108 | 0.3036 | 0.272785 | 1.932580 | 0.3097 | 0.277325 |
| grid-3 | simple_cnn | 0.001 | 64 | 5 | 1.672153 | 0.3966 | 0.386843 | 1.642183 | 0.3971 | 0.387713 |
| grid-4 | simple_cnn | 0.001 | 128 | 5 | 1.760523 | 0.3528 | 0.322806 | 1.725591 | 0.3530 | 0.325308 |
| **grid-5 (выбрана)** | **simple_cnn** | **0.003** | **64** | **5** | **1.548241** | **0.4390** | **0.430398** | **1.528632** | **0.4385** | **0.429496** |
| grid-6 | simple_cnn | 0.003 | 128 | 5 | 1.606952 | 0.4338 | 0.425122 | 1.578218 | 0.4236 | 0.412541 |

Baseline `linear-seed42` обучался на 10 000 train-изображениях с seed `42` и данными `processed/cifar10/v1`. Лучшая эпоха по validation loss — 3; записанное время обучения — 27.414 секунды. MLflow run ID: `8522bd3a833f4a06a218073b612eb8a2`.

Наличие `model.pt`, `config.yaml`, `metrics.json` и `confusion_matrix.png` во вкладке Artifacts baseline подтверждено при ручной проверке. В baseline и всех шести CNN-запусках `git_commit` записан как `unknown`; требование фиксации коммита ещё необходимо исправить и проверить новым запуском.

Выбрана CNN с `lr=0.003`, `batch_size=64`, seed `42` и checkpoint эпохи 5: у неё минимальный validation loss среди сетки — 1.548241, validation accuracy — 43.90%, macro-F1 — 0.430398. Итоговые test-метрики выбранного checkpoint: loss 1.528632, accuracy 43.85%, macro-F1 0.429496; test accuracy выше baseline (34.78%) на 9.07 процентного пункта. Выбор сделан только по validation loss, а test использован для итогового сравнения.

Серия CNN использовала 10 000 train-изображений и до 5 эпох на данных `processed/cifar10/v1`; результаты относятся к этому ограниченному CPU-режиму обучения.

| Запуск | MLflow run ID | Время из metrics.json, с |
|---|---|---:|
| grid-1 | `396a55ea88624e3781a637c843099b5b` | 84.491 |
| grid-2 | `2c1d6c4bcb834f8aaf1283419d98e121` | 72.089 |
| grid-3 | `3ff1189d7fbb46c39070344173e490c2` | 64.235 |
| grid-4 | `b03298c1842243dd81f9aa26db300952` | 53.472 |
| grid-5 | `7ca979cd2def4f9a8cd72c3874a354c7` | 64.585 |
| grid-6 | `7432a8435e2f4700928ebb7122bb526f` | 62.266 |

После экспериментов остановите инфраструктуру:

```bash
make infra-down
```

## Serving

Развёрнута CNN, выбранная в ДЗ №3 исключительно по validation loss:

| Параметр | Значение |
|---|---|
| MLflow experiment | `cifar10-simple-cnn` |
| Run | `cnn-lr0.003-bs64-seed42` |
| MLflow run ID | `7ca979cd2def4f9a8cd72c3874a354c7` |
| S3 модели | `s3://ai-project/models/cifar10-simple-cnn/cnn-lr0.003-bs64-seed42/` |
| Версия данных | `processed/cifar10/v1` |
| Triton model / version | `cifar_cnn` / `1` |
| Исполнение | CPU, ONNX Runtime, один экземпляр |
| API / интерактивная документация | `http://localhost:8080` / `http://localhost:8080/docs` |

```mermaid
flowchart LR
    Client[PNG или JPEG] --> API[FastAPI :8080]
    API --> Triton[Triton :8000, ONNX Runtime CPU]
    Triton --> API
    API --> Result[JSON: класс и 10 вероятностей]
    S3[(RustFS :9000)] -->|stats.json и классы| API
    S3 -->|model.pt и config.yaml| Export[Экспорт в ONNX]
    Export --> Repository[model_repository]
    Repository -->|read-only volume| Triton
```

[Пошаговая инструкция HW4](docs/HW4_RUNBOOK.md) содержит полный порядок запуска,
создание и восстановление копии S3-артефактов, критерии проверки, диагностику
и порядок сдачи через PR. После восстановления выбранного запуска повторное
обучение для serving не требуется. PostgreSQL и MLflow используются обучением;
для экспорта и serving нужны RustFS, затем Triton и API.

После подготовки окружения и восстановления S3-артефактов основной сценарий:

```bash
make export
make serve-up
make verify
make load-test
make serve-down
```

| Цель | Действие |
|---|---|
| `export` | Скачать выбранную модель, проверить экспорт и собрать model repository |
| `serve-up` | Собрать API и дождаться готовности API, Triton и RustFS |
| `verify` | Проверить все test-изображения через HTTP-обёртку |
| `load-test` | Выполнить режимы 1/2/5/10 workers и обновить отчёты |
| `serve-down` | Остановить все контейнеры этого Compose-проекта, сохранив volumes |

По умолчанию используется `configs/serving.yaml`. Путь можно изменить через
`SERVING_CONFIG`; Make передаёт его и CLI, и контейнеру API. Для контейнера файл
должен находиться в смонтированной папке `configs/`. Директория model repository
и имя модели должны соответствовать настройкам Triton в Compose.
Дополнительные CLI-аргументы задаются через `VERIFY_ARGS` и `LOAD_TEST_ARGS`:

```bash
make verify VERIFY_ARGS="--api-url http://localhost:8080 --workers 1"
make load-test LOAD_TEST_ARGS="--workers 1,2,5,10 --requests 1000 --warmup 50"
```

Для подготовки передачи данных проверяющему достаточно запустить только RustFS.
Порядок создания архива, контрольной суммы и публикации в GitHub Releases описан
в [инструкции передачи артефактов](docs/HW4_RUNBOOK.md#передача-архива-проверяющему).

### Подготовка артефактов

Настройки ДЗ №4 находятся в `configs/serving.yaml`. После `make setup` и запуска
RustFS командой `make s3-up` скачайте выбранную модель и метаданные её датасета:

```bash
uv run --locked python -m ai_project.serving_artifacts configs/serving.yaml
```

Загрузчик читает версию данных из `metrics.json`, архитектуру — из исходного
`config.yaml`. Он скачивает checkpoint, конфиг, метрики, manifest, JSON-аннотации
train/val/test и `stats.json`, но пока не скачивает изображения. Для уже сохранённого
S3 требуются артефакты запуска `cnn-lr0.003-bs64-seed42`; на пустом хранилище
восстановите точную копию модели и processed-версии по
[инструкции](docs/HW4_RUNBOOK.md#восстановление-на-пустом-s3).
Клонирование Git не переносит Docker volumes или файлы из `data/`.

Кэш расположен в `data/external/serving/`, разделяется по bucket и полному
S3-prefix и не попадает в Git. При повторном запуске проверяются ETag, размер
и локальный SHA-256; неповреждённые файлы повторно не скачиваются. Аннотации и
статистики сверяются с manifest, а версия данных — с training-конфигом.
Скачивание выполняется через временный файл с атомарной заменой готового файла.

Загрузчик возвращает пути и определение модели. Тесты загрузки, кэша и экспорта
запускаются командой:

```bash
uv run --locked python -m unittest discover -s tests -v
```

### Экспорт в ONNX

При работающем RustFS выполните из корня проекта:

```bash
uv run --locked python -m ai_project.export_model configs/serving.yaml
```

Скрипт восстанавливает выбранную CNN из исходного training-конфига, загружает
`model.pt` на CPU с `weights_only=True`, включает `eval()` и экспортирует ONNX.
Для установленного PyTorch 2.7 используется `dynamo=False`, opset 17 и динамическая
ось batch у входа `input` и выхода `logits`; веса встроены в один файл.

Перед публикацией скрипт проверяет ONNX-граф и сравнивает его логиты с PyTorch
через CPU ONNX Runtime для batch 1, 2, 8 и 64. Используются `rtol=0.0001` и
`atol=0.00001` из YAML; несовпадение завершает команду ошибкой до замены файлов.
На исходной выбранной CNN максимальная абсолютная ошибка составила примерно
`1.91e-6`. Численная эквивалентность экспорта и полный test через HTTP
проверены отдельно; результаты приведены ниже.

Создаются локальные файлы, исключённые из Git:

```text
model_repository/cifar_cnn/
├── config.pbtxt
├── export_metadata.json
└── 1/model.onnx
```

Шаблон `configs/triton/config.pbtxt.template` хранится в Git. Он задаёт ONNX Runtime,
FP32, вход `[3, 32, 32]`, выход `[10]`, max batch 64, dynamic batching с ожиданием
500 мкс и один CPU-экземпляр. Начинаем с одного экземпляра для небольшой CNN,
чтобы не создавать лишнюю конкуренцию за CPU. Фактическая производительность
этой конфигурации измерена в [нагрузочном тесте](reports/load_test.md).

В `export_metadata.json` записываются SHA-256 checkpoint и ONNX, версии библиотек,
результаты сравнения и Git-коммит/состояние рабочего дерева при экспорте.
Исторический training-коммит `unknown` сохраняется как есть. Экспорт не запускает
Triton; сервер запускается отдельно, как описано ниже.

### Запуск Triton на CPU

После экспорта запустите сервер из уже скачанного образа:

```bash
docker compose up -d --wait --wait-timeout 120 triton
docker compose ps triton
```

Сервис находится в профиле `serving`; явное указание `triton` в команде запускает
его без изменения сценариев ДЗ №2–3. Используется фиксированный образ
`nvcr.io/nvidia/tritonserver:26.09-py3`, GPU-устройства не запрашиваются.
Папка `model_repository` монтируется в `/models` только для чтения; если её нет,
сначала выполните экспорт. Хранилище и MLflow не нужны самому Triton после экспорта.

Healthcheck проверяет `/v2/health/ready`. Порты опубликованы на loopback хоста:
HTTP — `localhost:8000`, gRPC — `localhost:8001`, метрики — `localhost:8002`.
Внутри общей Compose-сети HTTP-адрес сервера — `http://triton:8000`.

```bash
curl -f http://localhost:8000/v2/health/ready
curl -f http://localhost:8000/v2/models/cifar_cnn/versions/1/ready
curl -f http://localhost:8000/v2/models/cifar_cnn/config
curl -f http://localhost:8002/metrics
```

В PowerShell при необходимости используйте `curl.exe` вместо `curl`.
Ready-эндпоинты возвращают HTTP 200 без тела. Реальная проверка подтвердила:
`cifar_cnn`, версия `1`, имеет статус READY; ONNX Runtime использует один
CPU-экземпляр, max batch 64 и queue delay 500 мкс. Inference через HTTP для batch
1, 8 и 64 совпал с PyTorch в допусках экспорта (максимальная абсолютная ошибка
`1.91e-6`); порт gRPC принимает TCP-соединения, metrics возвращает HTTP 200
со счётчиками inference. Полный test через обёртку проверен отдельным скриптом
и приведён в разделе проверки HTTP-метрик.

Для диагностики и остановки только сервера:

```bash
docker compose logs --tail=100 triton
docker compose stop triton
```

### HTTP-обёртка FastAPI

После экспорта модели соберите и запустите обёртку. Compose автоматически
поднимает Triton и RustFS; API стартует после готовности зависимостей:

```bash
docker compose build api
docker compose up -d --wait --wait-timeout 180 api
curl -f http://localhost:8080/health
```

Интерфейс API доступен на `http://localhost:8080/docs`. Пример запроса с PNG
из локального результата ДЗ №2 (можно заменить путь любым PNG/JPEG):

```bash
curl -f -F "file=@data/interim/images/test_00000.png" http://localhost:8080/predict
```

В PowerShell используйте `curl.exe`. Ответ содержит `class_id`, `class_name`,
массив из 10 `probabilities`, `model_name` и `model_version`.
Предобработка выполняет RGB → 32×32 → float32 / 255 → CHW → нормализация;
картинки 32×32 не ресайзятся. Mean/std читаются из `stats.json` версии данных,
указанной в метриках выбранного запуска, а имена классов — из аннотаций.
Softmax применяется к логитам Triton в обёртке.

Асинхронный клиент Triton создаётся один раз при старте и переиспользуется
в одном event loop; декодирование изображений выполняется в пуле потоков.
`GET /health` проверяет сервер и выбранную версию модели, при их недоступности
возвращает 503. Пустой/некорректный файл даёт 400, неподдерживаемый формат — 415,
отсутствующее поле `file` — 422, превышение лимита — 413. По умолчанию лимиты
составляют 10 МиБ на файл и 16 миллионов пикселей; они задаются в serving YAML.

Для проверки некорректного входа можно отправить README как файл:

```bash
curl -i -F "file=@README.md" http://localhost:8080/predict
```

Конфиг: `configs/serving.yaml`. Необязательные environment overrides:
`TRITON_HTTP_URL`, `TRITON_MODEL_NAME`, `TRITON_MODEL_VERSION`, `SERVING_STATS_PATH`.
В Compose `SERVING_PORT` задаёт host-порт API, контейнер слушает 8080.
`SERVING_STATS_PATH` должен указывать на доступный внутри контейнера файл;
например, файл в read-only mount `configs/`. При переопределении статистик
владелец конфигурации отвечает за их соответствие выбранной версии данных.
После изменения environment контейнер нужно пересоздать через Compose.

API устанавливает окружение через uv из lock-файла в `Dockerfile.serving`.
Для скачанных артефактов используется отдельный именованный volume `serving-cache`.
Конфиги смонтированы только для чтения; credentials передаются environment.
`.dockerignore` исключает из build context датасет, `.env`, модель и сторонние
локальные папки. Первый build скачивает зависимости; следующие используют
слой зависимостей и кэш uv.

Остановить только serving-сервисы, сохранив volumes:

```bash
docker compose stop api triton
```

Проверка работающего контейнера подтвердила HTTP 200 для PNG/JPEG и десяти
параллельных запросов. Вероятности совпали с PyTorch (max abs error менее `7.3e-8`);
для исходного test PNG нормализованный тензор побитово совпал с Dataset обучения.
Пустой/некорректный файл дал 400, а при временной остановке Triton `/health` и
`/predict` вернули 503 и восстановились после запуска сервера. Это smoke-проверка;
результаты проверки всех 10 000 test-изображений и нагрузки приведены ниже.

### Эталон test loss: исправление усреднения

В историческом ДЗ №3 loss считался как среднее значений loss батчей без учёта
их размера. На test из 10 000 изображений при batch size 64 получаются 156 полных
батчей и последний батч из 16 изображений. Старый расчёт придавал последнему
батчу тот же вес, что и полному, поэтому он не равен средней кросс-энтропии
по изображениям, требуемой `hw4.md`.

Переоценка того же checkpoint на всех test PNG, проверенных по SHA-256, дала:

| Метрика | Исходный metrics.json в S3 | Воспроизведённый старый расчёт | Среднее по изображениям |
|---|---:|---:|---:|
| Test loss | 1.5286316613 | 1.5286316613 | 1.5290781719 |
| Test accuracy | 0.4385000000 | 0.4385000000 | 0.4385000000 |
| Test macro-F1 | 0.4294955879 | 0.4294955879 | 0.4294955879 |

Старые метрики воспроизвелись без расхождений. Разница loss `0.0004465106`
объясняется определением среднего, а не ONNX, Triton или сменой весов.
Модель не переобучалась и не выбиралась заново по test. Исходный `metrics.json`
в S3 и таблица исторических экспериментов выше сохранены без изменений.

Отдельный эталон и исходный снимок метрик находятся в
[`reports/test_reference.json`](reports/test_reference.json): в нём записаны
SHA-256 checkpoint, метрик, статистик и test-аннотаций, количество изображений,
размеры батчей и результат проверки воспроизведения. Команда для повторения
(должен работать RustFS):

```bash
uv run --locked python -m ai_project.reference_metrics configs/serving.yaml
```

Скрипт использует локальные PNG из `reference.local_image_root` только после
проверки всех test-хешей; если полной корректной локальной копии нет, скачивает
только test в изолированный кэш. Несовпадение исторических метрик с заданными
`reference.reproduction_tolerances` приводит к ненулевому exit code.
Будущие обучения используют исправленный расчёт loss с весом по числу изображений.
При проверке сервиса необходимо показать сравнение с исходным S3-эталоном
и отдельно с исправленным средним; допуски HTTP-проверки из-за этой ошибки
не увеличивались. Проверка через `/predict` описана ниже.

### Проверка метрик через HTTP на всём test

После запуска RustFS, Triton и API выполните:

```bash
uv run --locked python -m ai_project.verify_service configs/serving.yaml
```

Скрипт загружает метаданные выбранного запуска из S3, проверяет SHA-256 всех test
PNG и отправляет каждый исходный файл в `POST /predict`. Клиент не выполняет
нормализацию и не обращается к inference Triton напрямую. По ответам API считаются
среднее `-log(p[истинный класс])`, accuracy и macro-F1. Четыре HTTP-worker используются
для ускорения проверки; порядок результатов для расчёта исторических батчей
сохраняется. Ограничения на число test-изображений у команды нет.

CPU-эталон `reports/test_reference.json` должен соответствовать хешам checkpoint,
исходных метрик, статистик и test-аннотаций. При смене исходного запуска сначала
пересоздайте его командой `ai_project.reference_metrics` из предыдущего раздела.
Средний по изображениям HTTP loss сравнивается с исправленным CPU-эталоном;
дополнительно loss тех же HTTP-предсказаний усредняется по историческим батчам
и сравнивается непосредственно с неизменённым `metrics.json` из S3. Accuracy
и macro-F1 используют исходные значения. Обе проверки loss обязательны;
разница между двумя определениями среднего не вычитается из результатов сервиса.

JSON-отчёт сохраняется в `reports/serving_metrics.json`, таблица печатается в консоль.
Если метрика выходит за допуск, ответ содержит неверные вероятности/версию модели
или не все изображения получили успешный ответ, exit code равен 1. При ошибке
запроса новые загрузки останавливаются; отчёт различает успешные, ошибочные и
необработанные изображения. Параметры можно менять без редактирования кода:

```bash
uv run --locked python -m ai_project.verify_service configs/serving.yaml \
  --api-url http://localhost:8080 --workers 4 \
  --loss-tolerance 0.0001 --accuracy-tolerance 0.0001 --macro-f1-tolerance 0.0001
```

В PowerShell запишите команду одной строкой или используйте обратную кавычку
вместо `\` для переноса. Допуски по умолчанию — абсолютные `1e-4` для каждой
метрики, задаются в YAML и переопределяются CLI. Для loss это запас относительно
проверенного расхождения логитов PyTorch/ONNX около `1.91e-6` и округлений FP32
при вычислении softmax/кросс-энтропии. Для accuracy `1e-4` соответствует одному
изображению из 10 000; macro-F1 также проверяется с абсолютным допуском `1e-4`,
поскольку усредняет оценки десяти классов. Эти допуски учитывают небольшую
численную погрешность, но не компенсируют известную ошибку старого усреднения loss.

Фактический прогон 1 декабря 2026 года: 10 000 из 10 000 изображений, ошибок HTTP
нет, exit code 0. Сырые итоговые значения и provenance сохранены в
[`reports/serving_metrics.json`](reports/serving_metrics.json).

| Метрика | Исходный S3 | Эталон того же определения | HTTP | Разница с эталоном | Допуск |
|---|---:|---:|---:|---:|---:|
| Test loss, среднее по изображениям | 1.5286316613¹ | 1.5290781719 | 1.5290781755 | 3.63e-9 | 1e-4 |
| Test accuracy | 0.4385000000 | 0.4385000000 | 0.4385000000 | 0 | 1e-4 |
| Test macro-F1 | 0.4294955879 | 0.4294955879 | 0.4294955879 | 0 | 1e-4 |
| Test loss, старое среднее по батчам | 1.5286316613 | 1.5286316613 | 1.5286316660 | 4.66e-9 | 1e-4 |

¹ Исходный S3 loss использует другое усреднение. Прямая разница с HTTP loss по
изображениям составляет около `0.0004465142` и превышает `1e-4`; причина полностью
воспроизведена в предыдущем разделе. Поэтому проверяются оба определения loss,
а исходное число не заменяется исправленным и не объявляется совпавшим напрямую.

Проверка подмены нормализации также выполнена на полном test: отдельный контейнер
API на порту 8081 использовал `mean=[0,0,0]`, `std=[1,1,1]`. Его health оставался
успешным, все 10 000 запросов вернули корректный JSON, но loss вырос до
`3.0078044920`, accuracy упала до `0.1570`, macro-F1 — до `0.0623467704`.
Верификатор завершился с кодом **1**, как и требуется. Результат сохранён в
[`reports/serving_metrics_wrong_stats.json`](reports/serving_metrics_wrong_stats.json).
Исходные S3 `metrics.json` и `stats.json` проверены по SHA-256 и не изменились.

Повторить отрицательную проверку можно в отдельном контейнере, сохранив основной
API и его статистики. Команды для Unix после обычного запуска serving:

```bash
printf '%s\n' '{"mean":[0,0,0],"std":[1,1,1]}' > data/external/serving/negative_stats.json
docker compose run -d --no-deps --name ai-project-verify-wrong-stats \
  -p 127.0.0.1:8081:8080 -e SERVING_STATS_PATH=/app/negative_stats.json \
  -v "$(pwd)/data/external/serving/negative_stats.json:/app/negative_stats.json:ro" api
# Дождитесь HTTP 200 от health диагностической обёртки.
curl -f http://localhost:8081/health
negative_exit=0
uv run --locked python -m ai_project.verify_service configs/serving.yaml \
  --api-url http://localhost:8081 --report reports/serving_metrics_wrong_stats.json || negative_exit=$?
# Остановите и удалите только диагностический контейнер, затем проверьте ожидаемый код 1.
docker stop ai-project-verify-wrong-stats
docker rm ai-project-verify-wrong-stats
test "$negative_exit" -eq 1
```

Время функционального прогона не является результатом нагрузочного теста.

### Нагрузочный тест обёртки

После запуска serving выполните с хоста:

```bash
uv run --locked python -m ai_project.load_test configs/serving.yaml \
  --workers 1,2,5,10 --requests 1000 --warmup 50 --seed 42
```

Параметры также задаются в секции `load_test` YAML. Для каждого числа workers
выполняется отдельный прогрев и измерение; режимы не пересекаются. Worker — одна
корутина, которая отправляет следующий запрос после завершения предыдущего.
Случайная последовательность test PNG одинакова для всех режимов, seed фиксирован;
файлы проверены по SHA-256 и прочитаны в память до начала таймеров.

Отчёт [reports/load_test.md](reports/load_test.md) генерируется скриптом, включая
таблицу и выводы. [CSV](reports/load_test_raw.csv) содержит каждый запрос, его фазу,
worker, файл, SHA-256, HTTP-статус, длительность и ошибку.
[JSON](reports/load_test.json) сохраняет агрегаты, условия и разности счётчиков
Triton. В статистику не входит прогрев; RPS учитывает только успешные ответы и
полное время измеряемой фазы. Среднее/медиана/p90/p95 считаются по успешным
измеряемым запросам, ошибки сохраняются отдельно. Невалидный ответ модели также
считается ошибкой; если ошибки были или фаза неполна, команда возвращает код 1.

Фактические замеры этой работы выполнялись Linux-клиентом в общей Compose-сети;
Windows-хост и Docker Desktop делили ресурсы между клиентом и сервисами.
Запуск с Windows-хоста через опубликованный порт — другая сетевая трасса, поэтому
его задержки могут отличаться. Чтобы повторить размещение клиента, сначала
сохраните параметры хоста (Unix shell):

```bash
uv run --locked python - <<'PY'
import json
from pathlib import Path
from ai_project.load_test import machine_context
path = Path("data/external/serving/load_test_host.json")
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(machine_context(), ensure_ascii=False), encoding="utf-8")
PY
docker compose run --rm --no-deps --entrypoint python \
  -v "$(pwd)/ai_project:/app/ai_project:ro" \
  -v "$(pwd)/reports:/app/reports" \
  -v "$(pwd)/data/interim:/app/data/interim:ro" \
  -v "$(pwd)/data/external/serving/load_test_host.json:/app/load_test_host.json:ro" \
  api -m ai_project.load_test configs/serving.yaml \
  --workers 1,2,5,10 --requests 1000 --warmup 50 --seed 42 \
  --api-url http://api:8080 --triton-url http://triton:8000 \
  --host-context /app/load_test_host.json \
  --placement "Linux client and services in one Compose network on the same host."
```

Этот запуск переиспользует готовый образ API; код клиента монтируется read-only,
пересборка образа не требуется. Генерируемые отчёты записываются в папку `reports`
репозитория. Все запросы предсказания проходят через обёртку; прямые запросы к
Triton используются только для чтения версии, конфигурации и счётчиков.

Сохранённый прогон 01.12.2026 обработал 4 000 измеряемых и 200 прогревочных запросов
без ошибок. RPS для 1/2/5/10 workers: **72.23 / 98.50 / 132.08 / 159.59**;
p95: **23.80 / 33.38 / 62.52 / 106.06 мс**. В проверенном диапазоне RPS продолжал
расти, поэтому точка насыщения не подтверждена; рост конкурентности увеличивал
также задержку. Полные средние, медианы, p90, условия и пять предложений выводов —
в [отчёте](reports/load_test.md). CSV независимо пересчитан: все агрегаты совпали
с JSON, а счётчики Triton подтвердили ровно 1 000 inference на измеряемую фазу.
