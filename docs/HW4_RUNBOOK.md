# Запуск и проверка ДЗ №4

Требования: [hw4.md](../hw4.md). Параметры: [configs/serving.yaml](../configs/serving.yaml).
Команды выполняются из корня репозитория в Unix shell: Linux, macOS или WSL.
Нужны Python 3.11, uv, GNU Make и работающий Docker с Linux-контейнерами и Compose v2.
В PowerShell используйте `curl.exe`; переносы `\` в примерах замените обратной
кавычкой либо запишите команду одной строкой.

## Что разворачивается

Используется выбранный по validation loss запуск `cifar10-simple-cnn / cnn-lr0.003-bs64-seed42`,
checkpoint эпохи 5, seed 42, данные `processed/cifar10/v1`. В Triton модель называется
`cifar_cnn`, версия `1`: ONNX Runtime, FP32, один CPU-экземпляр, max batch 64,
dynamic batching с queue delay 500 мкс. GPU не требуется.

| Сервис | Адрес с хоста | Назначение |
|---|---|---|
| RustFS | `http://localhost:9000` | S3 с моделью и версией данных |
| RustFS Console | `http://localhost:9001` | Просмотр S3 |
| Triton | `http://localhost:8000` | Inference и readiness |
| Triton gRPC | `localhost:8001` | gRPC-порт |
| Triton metrics | `http://localhost:8002/metrics` | Метрики сервера |
| API | `http://localhost:8080` | `/health`, `/predict` |
| API docs | `http://localhost:8080/docs` | Ручной запрос PNG/JPEG |

Для serving не требуется запускать PostgreSQL, MLflow или training-контейнер.
Выбранный checkpoint уже обучен; экспорт восстанавливает его из S3.

## Подготовка окружения

При проверке текущей реализации используйте ветку `codex/hw4-triton`.
После слияния HW4 через PR исходной веткой станет `main`.

```bash
make setup
if [ ! -f .env ]; then
  cp .env.example .env
fi
make check
docker compose up -d --wait --wait-timeout 120 rustfs
docker compose run --rm s3-init
```

Сохраните существующий `.env`, если инфраструктура уже использовалась.
Compose читает его для настроек контейнеров, Python CLI загружает его через dotenv.
Настройки по умолчанию: S3 bucket `ai-project`, endpoint хоста `http://localhost:9000`;
внутри Compose S3 доступен как `http://rustfs:9000`. Credentials берутся из `.env`.
Смена host-порта API через `SERVING_PORT` требует также изменения `api.url` в YAML
или передачи `--api-url` клиентским командам.

## Как передать исходную модель и данные

Git хранит код, конфиги и отчёты. Docker volumes, checkpoint и processed PNG
в Git не входят. Для воспроизведения опубликованных метрик проверяющему нужна
точная копия следующих S3-prefix:

```text
models/cifar10-simple-cnn/cnn-lr0.003-bs64-seed42/
    model.pt
    config.yaml
    metrics.json
    confusion_matrix.png
processed/cifar10/v1/
    images/
    annotations/train.json
    annotations/val.json
    annotations/test.json
    stats.json
    manifest.json
```

Сохраните оба prefix из работающего исходного RustFS в игнорируемую папку `data/`:

```bash
set -e
docker compose up -d --wait --wait-timeout 120 rustfs
mkdir -p data/hw4-backup
docker compose run --rm --no-deps --entrypoint aws \
  -v "$(pwd)/data/hw4-backup:/backup" s3-init \
  --endpoint-url http://rustfs:9000 s3 sync s3://ai-project /backup \
  --exclude "*" \
  --include "models/cifar10-simple-cnn/cnn-lr0.003-bs64-seed42/*" \
  --include "processed/cifar10/v1/*"
tar -czf data/hw4-artifacts.tar.gz -C data/hw4-backup \
  models/cifar10-simple-cnn/cnn-lr0.003-bs64-seed42 processed/cifar10/v1
docker compose stop rustfs
```

Проверьте успешный код завершения `s3 sync` до создания архива. Архив содержит
модель и данные, без `.env` и credentials; передайте его проверяющему отдельно
или разместите во внешнем хранилище. В текущем репозитории публичная ссылка на
этот архив ещё не задана: передача точных S3-артефактов остаётся условием сдачи.
Команды приведены для bucket из конфигурации по умолчанию.

### Передача архива проверяющему

Если ноутбук перегрелся, создание архива выполняется позже. Для чтения артефактов
достаточно RustFS; Triton, API, MLflow и обучение в этой процедуре не запускаются.
В PowerShell из корня проекта можно выполнить следующий блок после запуска Docker Desktop:

```powershell
$ErrorActionPreference = 'Stop'
docker compose up -d --wait --wait-timeout 120 rustfs
if ($LASTEXITCODE -ne 0) { throw 'RustFS startup failed' }
try {
    New-Item -ItemType Directory -Force data/hw4-backup | Out-Null
    $backupPath = (Resolve-Path data/hw4-backup).Path
    docker compose run --rm --no-deps --entrypoint aws -v "${backupPath}:/backup" s3-init --endpoint-url http://rustfs:9000 s3 sync s3://ai-project /backup --exclude '*' --include 'models/cifar10-simple-cnn/cnn-lr0.003-bs64-seed42/*' --include 'processed/cifar10/v1/*'
    if ($LASTEXITCODE -ne 0) { throw 'S3 backup failed' }
    tar.exe -czf data/hw4-artifacts.tar.gz -C data/hw4-backup models/cifar10-simple-cnn/cnn-lr0.003-bs64-seed42 processed/cifar10/v1
    if ($LASTEXITCODE -ne 0) { throw 'Archive creation failed' }
    $archiveHash = (Get-FileHash data/hw4-artifacts.tar.gz -Algorithm SHA256).Hash.ToLowerInvariant()
    "$archiveHash  hw4-artifacts.tar.gz" | Set-Content -Encoding ascii data/hw4-artifacts.sha256
    Get-Item data/hw4-artifacts.tar.gz, data/hw4-artifacts.sha256 | Select-Object Name, Length
} finally {
    docker compose stop rustfs
}
```

Контрольную сумму готового архива в Unix можно получить командой:

```bash
uv run --locked python - <<'PY'
import hashlib
from pathlib import Path
archive = Path("data/hw4-artifacts.tar.gz")
digest = hashlib.sha256()
with archive.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
Path("data/hw4-artifacts.sha256").write_text(
    f"{digest.hexdigest()}  {archive.name}\n", encoding="ascii"
)
PY
```

Передайте два файла: `hw4-artifacts.tar.gz` и `hw4-artifacts.sha256`.
Архив включает только выбранный run и processed-версию; credentials берутся
проверяющим из собственного `.env`. Оба файла находятся в игнорируемой папке `data/`.

Разместить их рядом с репозиторием можно как вложения GitHub Release:

1. После слияния HW4 через PR откройте репозиторий → **Releases → Draft a new release**.
2. Создайте tag, например `hw4-v1`, на `main`, содержащем влитый PR.
3. Прикрепите оба файла в поле вложений, затем нажмите **Publish release**.
4. Отправьте проверяющему ссылки на репозиторий, влитый PR и опубликованный release.
   После публикации добавьте действительную ссылку на артефакты в README через PR.

GitHub поддерживает вложения release размером менее 2 GiB каждое;
см. [порядок публикации](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository)
и [ограничения assets](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases).
Проверьте доступ проверяющего к release. Если архив больше этого ограничения,
разместите его во внешнем хранилище и передайте ссылку на скачивание вместе с SHA-256.
Встроенный GitHub `Source code.zip` содержит исходники; данные находятся в отдельно
прикреплённом `hw4-artifacts.tar.gz`.

Перед восстановлением проверяющий может сверить скачанную копию (из корня проекта):

```bash
uv run --locked python - <<'PY'
import hashlib
from pathlib import Path
expected = Path("data/hw4-artifacts.sha256").read_text(encoding="ascii").split()[0]
digest = hashlib.sha256()
with Path("data/hw4-artifacts.tar.gz").open("rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
if digest.hexdigest() != expected:
    raise SystemExit("Artifact archive SHA-256 mismatch")
print("Archive SHA-256: PASS")
PY
```

### Восстановление на пустом S3

После подготовки окружения поместите полученный архив в `data/hw4-artifacts.tar.gz`.
Импорт предназначен для нового хранилища с пустыми целевыми prefix; существующая
рабочая модель и immutable-версия данных сохраняются в своём окружении.

```bash
set -e
mkdir -p data/hw4-backup
tar -xzf data/hw4-artifacts.tar.gz -C data/hw4-backup
docker compose run --rm --no-deps --entrypoint aws \
  -v "$(pwd)/data/hw4-backup:/backup:ro" s3-init \
  --endpoint-url http://rustfs:9000 s3 sync /backup s3://ai-project \
  --exclude "*" \
  --include "models/cifar10-simple-cnn/cnn-lr0.003-bs64-seed42/*" \
  --include "processed/cifar10/v1/*"
uv run --locked python -m ai_project.serving_artifacts configs/serving.yaml
```

Загрузчик проверяет manifest и хеши метаданных. Эталон
[test_reference.json](../reports/test_reference.json) привязан к checkpoint SHA-256
`645b3c995036eb07eb7e229d3dbc38af86d8b22a70470dba8bd39ac87436ac17`
и хешам метрик, статистик и test-аннотаций. Команда verify проверит это соответствие.
Повторное обучение создаёт новые артефакты и требует собственной проверки эталона;
для сохранённых в отчётах результатов используйте точную копию выбранного запуска.

Если исходные S3-prefix уже доступны, переходите к экспорту без импорта архива.
`make ingest` и `make data` нужны для создания датасета ДЗ №2; восстановленная
processed-версия уже содержит изображения и аннотации для serving-проверок.

## Экспорт, запуск и проверка

Сначала экспортируйте модель, затем запустите API с зависимостями:

```bash
make export
make serve-up
docker compose ps api triton rustfs
curl -f http://localhost:8080/health
```

Экспорт создаёт игнорируемый `model_repository/cifar_cnn/1/model.onnx`,
`config.pbtxt` и `export_metadata.json`. Triton монтирует repository read-only.
API стартует после готовности RustFS, завершения init и readiness Triton.
`/health` возвращает `status=ok`, `model_name=cifar_cnn`, `model_version=1`.

Полный test и нагрузка:

```bash
make verify
make load-test LOAD_TEST_ARGS="--workers 1,2,5,10 --requests 1000 --warmup 50 --seed 42"
make check
uv run --locked python -m unittest discover -s tests -v
```

При отсутствии локальных test PNG loader скачает только test из восстановленной
processed-версии; имеющиеся файлы используются после проверки SHA-256.
Верификатор отправляет все 10 000 изображений через обёртку, печатает таблицу
и возвращает ненулевой exit code при несовпадении метрик или ошибках запросов.
Описание двух определений loss и допусков находится в
[README](../README.md#эталон-test-loss-исправление-усреднения).

Для ручного запроса используйте любой PNG/JPEG или файл из `data/interim`, если
сохранился локальный результат pipeline:

```bash
sample_image=data/interim/images/test_00000.png
if [ ! -f "$sample_image" ]; then
  sample_image=data/external/serving/datasets/ai-project/processed/cifar10/v1/images/test_00000.png
fi
curl -f -F "file=@${sample_image}" http://localhost:8080/predict
curl -i -F "file=@README.md" http://localhost:8080/predict
```

Первый ответ содержит класс, десять вероятностей с суммой 1 и имя/версию модели.
Текстовый файл получает HTTP 400; curl без `--fail` покажет этот ответ как
успешную передачу, поэтому проверяйте HTTP-статус. JPEG и пустой файл также
проверяются тестами API. Подмена mean/std на отдельном контейнере и вариант
Linux-клиента для нагрузки описаны в [README](../README.md#serving).

## Результаты и диагностика

| Проверка | Сохранённый результат |
|---|---|
| CPU-эталон, тот же checkpoint | [test_reference.json](../reports/test_reference.json) |
| Все 10 000 изображений через HTTP | [serving_metrics.json](../reports/serving_metrics.json), PASS |
| Неверные mean/std, все 10 000 изображений | [serving_metrics_wrong_stats.json](../reports/serving_metrics_wrong_stats.json), ожидаемый FAIL и exit code 1 |
| 1/2/5/10 workers, 1 000 запросов каждый | [load_test.md](../reports/load_test.md), ошибок 0 |
| Все запросы нагрузки, включая прогрев | [load_test_raw.csv](../reports/load_test_raw.csv), 4 200 записей |
| Условия и агрегаты нагрузки | [load_test.json](../reports/load_test.json) |

Текущий HTTP loss по изображениям — `1.5290781755`, accuracy — `0.4385`,
macro-F1 — `0.4294955879`. Исходный S3 loss использует старое усреднение по батчам;
сравнение выполняется отдельно для обоих определений. Нагрузочный отчёт относится
к Linux-клиенту внутри общей Docker-сети на Windows/WSL2-хосте; прямой запуск
клиента с хоста использует другой сетевой маршрут и может дать другие задержки.

| Симптом | Что проверить |
|---|---|
| Отсутствует `model_repository` | Выполнить экспорт до запуска Triton |
| `NoSuchKey` / отсутствует выбранный run | Наличие обоих исходных S3-prefix, bucket и версии в YAML |
| `/health` отвечает 503 | Логи API/Triton и readiness конкретной версии модели |
| Verify сообщает о другом эталоне | Хеши модели, метрик, stats и аннотаций; целостность восстановленной копии |
| Verify не проходит метрики | Статистики выбранной версии и отсутствие случайного `SERVING_STATS_PATH` override |
| Повторный запуск потерял доступ к PostgreSQL | Использование прежнего `.env` и пароля существующего volume |

```bash
docker compose logs --tail=100 api triton
curl -f http://localhost:8000/v2/health/ready
curl -f http://localhost:8000/v2/models/cifar_cnn/versions/1/ready
curl -f http://localhost:8002/metrics
```

После проверки остановите serving, сохранив данные:

```bash
make serve-down
```

`make serve-down` останавливает все сервисы текущего Compose-проекта, включая
RustFS, PostgreSQL и MLflow, сохраняя containers, networks и именованные volumes.
Чтобы остановить только API и Triton, используйте `docker compose stop api triton`.
Новую приёмку с пустыми volumes
нужно выполнять в отдельном тестовом окружении, учитывая занятые host-порты.

## Что ещё требуется перед сдачей

Цели Makefile `export`, `serve-up`, `verify`, `load-test`, `serve-down` добавлены;
их команды проверены через GNU Make dry-run без запуска сервисов.
Путь к конфигу задаётся `SERVING_CONFIG`, дополнительные параметры —
`VERIFY_ARGS` и `LOAD_TEST_ARGS`; прежний `CONFIG` экспериментов ДЗ №3 сохранён.
Нужно выполнить полный сценарий с чистого окружения и предоставленной копией S3-артефактов.
Ранее выполненные интеграционные проверки не заменяют эту отдельную приёмку.

Изменения продолжаются в `codex/hw4-triton`. После успешных проверок создаётся
pull request в `main`; слияние выполняется через PR после прохождения CI.
Для сдачи нужны ссылка на репозиторий и ссылка на влитый PR.
Текущий статус каждого пункта хранится в [HW4_PLAN.md](../HW4_PLAN.md).
