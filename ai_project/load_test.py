"""Measure sequential HTTP workers against the image wrapper, with separate warmup."""

from __future__ import annotations

import asyncio
import csv
import json
import os
import platform
import random
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

import httpx
import numpy as np
import typer

from ai_project.config import PROJ_ROOT
from ai_project.export_model import git_provenance
from ai_project.serving_artifacts import load_serving_artifacts, read_mapping, sha256
from ai_project.test_data import prepare_test_dataset
from ai_project.verify_service import prediction_values

app = typer.Typer(help=__doc__)


def command_json(arguments: list[str]) -> Any:
    try:
        return json.loads(
            subprocess.check_output(
                arguments,
                text=True,
                encoding="utf-8",
                errors="replace",
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def machine_context() -> dict[str, Any]:
    """Record observed machine facts; unavailable details remain explicitly unknown."""
    context: dict[str, Any] = {
        "os": platform.platform(),
        "architecture": platform.machine(),
        "cpu": platform.processor() or "unknown",
        "physical_cores": None,
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "container": Path("/.dockerenv").exists(),
    }
    if platform.system() == "Windows":
        processors = command_json(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,"
                "NumberOfLogicalProcessors | ConvertTo-Json -Compress",
            ]
        )
        if processors:
            processors = processors if isinstance(processors, list) else [processors]
            context["cpu"] = "; ".join(p["Name"].strip() for p in processors)
            context["physical_cores"] = sum(p["NumberOfCores"] for p in processors)
            context["logical_cpus"] = sum(p["NumberOfLogicalProcessors"] for p in processors)
    elif Path("/proc/cpuinfo").is_file():
        entries = []
        for block in Path("/proc/cpuinfo").read_text().strip().split("\n\n"):
            entries.append(
                {
                    key.strip(): value.strip()
                    for line in block.splitlines()
                    if ":" in line
                    for key, value in [line.split(":", 1)]
                }
            )
        if entries:
            context["cpu"] = entries[0].get("model name", context["cpu"])
            cores = {
                (e["physical id"], e["core id"])
                for e in entries
                if "physical id" in e and "core id" in e
            }
            context["physical_cores"] = len(cores) or None
    elif platform.system() == "Darwin":
        for key, setting in (
            ("physical_cores", "hw.physicalcpu"),
            ("logical_cpus", "hw.logicalcpu"),
        ):
            try:
                context[key] = int(subprocess.check_output(["sysctl", "-n", setting], text=True))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
    context["docker"] = command_json(
        [
            "docker",
            "info",
            "--format",
            '{"cpus":{{.NCPU}},"memory_bytes":{{.MemTotal}},'
            '"os":{{json .OperatingSystem}},"architecture":{{json .Architecture}},'
            '"server_version":{{json .ServerVersion}}}',
        ]
    )
    context["source_revision"] = git_provenance()
    return context


@dataclass(frozen=True)
class RequestSample:
    workers: int
    phase: str
    request_index: int
    worker_id: int
    file_name: str
    image_sha256: str
    elapsed_ms: float
    status_code: int | None
    success: bool
    error: str


async def run_phase(
    client: httpx.AsyncClient,
    images: list[dict[str, Any]],
    workers: int,
    phase: str,
    classes: list[str],
    model_name: str,
    model_version: str,
) -> tuple[list[RequestSample], float]:
    """One coroutine per worker; its next request starts after the previous response."""
    samples: list[RequestSample] = []

    async def worker(worker_id: int) -> None:
        for index in range(worker_id, len(images), workers):
            image = images[index]
            status = None
            error = ""
            started = time.perf_counter()
            try:
                try:
                    response = await client.post(
                        "predict",
                        files={
                            "file": (Path(image["file_name"]).name, image["content"], "image/png")
                        },
                    )
                finally:
                    # HTTPX reads the complete body before returning; exclude JSON validation.
                    elapsed_ms = (time.perf_counter() - started) * 1000
                status = response.status_code
                response.raise_for_status()
                prediction_values(
                    response.json(), classes, model_name, model_version, image["label"]
                )
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as failure:
                error = str(failure) or type(failure).__name__
            samples.append(
                RequestSample(
                    workers,
                    phase,
                    index,
                    worker_id,
                    image["file_name"],
                    image["sha256"],
                    elapsed_ms,
                    status,
                    not error,
                    error,
                )
            )

    started = time.perf_counter()
    await asyncio.gather(*(worker(i) for i in range(workers)))
    elapsed = time.perf_counter() - started
    return sorted(samples, key=lambda s: s.request_index), elapsed


def summarize(samples: list[RequestSample], elapsed: float) -> dict[str, Any]:
    if not samples or elapsed <= 0 or any(s.phase != "measured" for s in samples):
        raise ValueError("Summary requires measured requests and a positive phase duration")
    times = [s.elapsed_ms for s in samples if s.success]
    summary: dict[str, Any] = {
        "workers": samples[0].workers,
        "requests": len(samples),
        "successful_requests": len(times),
        "errors": len(samples) - len(times),
        "elapsed_seconds": elapsed,
        "rps": len(times) / elapsed,
    }
    summary.update(
        {
            "mean_ms": float(np.mean(times)) if times else None,
            "median_ms": float(np.median(times)) if times else None,
            "p90_ms": float(np.percentile(times, 90, method="linear")) if times else None,
            "p95_ms": float(np.percentile(times, 95, method="linear")) if times else None,
        }
    )
    return summary


async def triton_stats(client: httpx.AsyncClient, model_name: str, version: str) -> dict[str, Any]:
    response = await client.get(f"v2/models/{model_name}/versions/{version}/stats")
    response.raise_for_status()
    return next(
        s
        for s in response.json()["model_stats"]
        if s["name"] == model_name and s["version"] == version
    )


def counter_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    requests = int(after["inference_stats"]["success"]["count"]) - int(
        before["inference_stats"]["success"]["count"]
    )
    executions = int(after["execution_count"]) - int(before["execution_count"])
    inferences = int(after["inference_count"]) - int(before["inference_count"])
    queue_ns = int(after["inference_stats"]["queue"]["ns"]) - int(
        before["inference_stats"]["queue"]["ns"]
    )
    infer_ns = int(after["inference_stats"]["compute_infer"]["ns"]) - int(
        before["inference_stats"]["compute_infer"]["ns"]
    )
    return {
        "requests": requests,
        "executions": executions,
        "inferences": inferences,
        "average_batch_size": inferences / executions if executions else None,
        "mean_queue_ms": queue_ns / requests / 1e6 if requests else None,
        "mean_compute_infer_ms": infer_ns / requests / 1e6 if requests else None,
    }


def conclusions(rows: list[dict[str, Any]]) -> str:
    first, last = rows[0], rows[-1]
    if any(row["errors"] or row["p95_ms"] is None for row in rows):
        return (
            "В измерениях есть ошибки; их время и причины сохранены в CSV. "
            "RPS учитывает только успешные ответы, поэтому результат нельзя считать "
            "подтверждением стабильной работы. Сначала следует устранить ошибки и повторить тест."
        )
    best = max(rows, key=lambda row: row["rps"])
    sentences = [
        f"При росте workers с {first['workers']} до {last['workers']} RPS изменился "
        f"с {first['rps']:.2f} до {last['rps']:.2f} "
        f"(в {last['rps'] / first['rps']:.2f} раза).",
        f"За это же время p95 изменился с {first['p95_ms']:.2f} до {last['p95_ms']:.2f} мс; "
        "это полная задержка запроса, включающая HTTP и ожидание, а не только вычисления модели.",
    ]
    if best is last:
        sentences.append(
            f"Максимальный наблюдаемый RPS ({best['rps']:.2f}) получен при "
            f"{best['workers']} workers; насыщение в исследованном диапазоне не подтверждено."
        )
    else:
        sentences.append(
            f"Максимальный наблюдаемый RPS ({best['rps']:.2f}) получен при "
            f"{best['workers']} workers: дальнейшее увеличение конкурентности в этом прогоне "
            "уже не дало более высокого RPS."
        )
    diagnostic = last["triton_delta"]
    sentences.append(
        f"При {last['workers']} workers средний фактический batch равен "
        f"{diagnostic['average_batch_size']:.2f}, среднее ожидание в очереди Triton — "
        f"{diagnostic['mean_queue_ms']:.2f} мс; это только серверная часть полной задержки."
    )
    sentences.append(
        "Клиент и сервис делят ресурсы машины, а HTTP, декодирование и планирование "
        "добавляют расходы: точно выделить узкое место без профилирования CPU нельзя."
    )
    return " ".join(sentences)


def markdown_report(report: dict[str, Any]) -> str:
    context = report["client_environment"]
    host = report.get("host_environment") or context
    runtime = report["triton"]
    model = runtime["model_config"]
    lines = [
        "# Нагрузочный тест HTTP-обёртки",
        "",
        f"Дата UTC: {report['created_at_utc']}",
        "",
        "| Workers | Запросов | Ошибок | RPS | Среднее, мс | Медиана, мс | p90, мс | p95, мс |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in report["results"]:
        durations = [
            "—" if row[key] is None else f"{row[key]:.2f}"
            for key in ("mean_ms", "median_ms", "p90_ms", "p95_ms")
        ]
        lines.append(
            f"| {row['workers']} | {row['requests']} | {row['errors']} | {row['rps']:.2f} | "
            + " | ".join(durations)
            + " |"
        )
    lines += [
        "",
        "## Условия и методика",
        "",
        f"- Размещение: {report['placement']}",
        f"- CPU хоста: {host['cpu']}; физических ядер: {host['physical_cores']}; "
        f"логических CPU: {host['logical_cpus']}.",
        f"- ОС хоста: {host['os']}.",
        f"- Клиент: {context['os']}; Python {context['python']}; "
        f"видимых логических CPU: {context['logical_cpus']}.",
        f"- Docker хоста: `{json.dumps(host.get('docker'), ensure_ascii=False)}`.",
        f"- Triton: image `{runtime['configured_image']}`, runtime "
        f"`{runtime['server']['version']}`, backend `{model['backend']}`; GPU не запрошен.",
        f"- Модель: `{report['model_name']}`, версия `{report['model_version']}`; "
        f"instance_group: `{json.dumps(model['instance_group'])}`.",
        f"- max_batch_size: {model['max_batch_size']}; dynamic_batching: "
        f"`{json.dumps(model.get('dynamic_batching', {}))}`.",
        f"- Источник: `s3://{report['source']['bucket']}/{report['source']['model_prefix']}/`; "
        f"данные `{report['source']['data_version']}`; checkpoint SHA-256 "
        f"`{report['source']['checkpoint_sha256']}`.",
        f"- URL обёртки: `{report['api_url']}`. Только `POST /predict`, исходные PNG, multipart.",
        f"- Seed {report['seed']}; случайный выбор test с возвращением. Одинаковая "
        "последовательность изображений во всех режимах, PNG заранее прочитаны в память.",
        f"- Для каждого режима отдельно {report['warmup_requests']} прогревочных и "
        f"{report['measured_requests']} измеряемых запросов. Прогрев не входит в таблицу.",
        "- Режимы выполняются последовательно. Каждый worker — одна корутина с одним "
        "незавершённым запросом; HTTP-соединения переиспользуются после прогрева.",
        "- Таймер perf_counter: от вызова HTTP POST до получения полного тела ответа, "
        "включая ожидание соединения. Проверка JSON выполняется после остановки таймера.",
        "- Задержки считаются по успешным измеряемым ответам; перцентили NumPy linear. "
        "RPS = успешные ответы / полное wall-clock время измеряемой фазы (с ошибками).",
        "- CSV сохраняет также прогрев и ошибки с длительностями; столбец phase "
        "позволяет исключить warmup. JSON содержит условия, статистику и счётчики Triton.",
        "",
        "## Наблюдения Triton",
        "",
        "Разности счётчиков сняты непосредственно до и после измеряемой фазы, после прогрева.",
        "",
        "| Workers | Inferences | Executions | Средний batch | Очередь, мс | Compute infer, мс |",
        "|---|---|---|---|---|---|",
    ]
    for row in report["results"]:
        d = row["triton_delta"]

        def display(value: float | None) -> str:
            return "—" if value is None else f"{value:.3f}"

        lines.append(
            f"| {row['workers']} | {d['inferences']} | {d['executions']} | "
            f"{display(d['average_batch_size'])} | {display(d['mean_queue_ms'])} | "
            f"{display(d['mean_compute_infer_ms'])} |"
        )
    lines += [
        "",
        "## Выводы",
        "",
        conclusions(report["results"]),
        "",
        f"Полнота и отсутствие ошибок: **{'PASS' if report['passed'] else 'FAIL'}**.",
        "",
        "Файлы: [сырые запросы](load_test_raw.csv), [метаданные и агрегаты](load_test.json).",
        "",
    ]
    return "\n".join(lines)


def load_test(
    config_path: Path,
    *,
    workers: list[int] | None = None,
    requests: int | None = None,
    warmup: int | None = None,
    seed: int | None = None,
    api_url: str | None = None,
    triton_url: str | None = None,
    placement: str = "Клиент на хосте и сервисы Docker Compose на одной машине.",
    host_context: Path | None = None,
) -> dict[str, Any]:
    config = read_mapping(config_path)
    settings = config["load_test"]
    counts = workers if workers is not None else list(settings["workers"])
    measured = requests if requests is not None else int(settings["measured_requests"])
    preheat = warmup if warmup is not None else int(settings["warmup_requests"])
    chosen_seed = seed if seed is not None else int(settings["seed"])
    timeout = float(settings["request_timeout_seconds"])
    if (
        not counts
        or any(n < 1 for n in counts)
        or len(set(counts)) != len(counts)
        or measured < 1000
        or preheat < 1
        or timeout <= 0
        or not np.isfinite(timeout)
    ):
        raise ValueError(
            "Require unique positive workers, requests >=1000 and positive warmup/timeout"
        )
    artifacts = load_serving_artifacts(config_path)
    local = config["reference"].get("local_image_root")
    dataset = prepare_test_dataset(
        artifacts, PROJ_ROOT / local if local else None, config["reference"]["download_workers"]
    )
    rng = random.Random(chosen_seed)
    chosen = [dataset.records[rng.randrange(len(dataset))] for _ in range(preheat + measured)]
    contents = {r["file_name"]: (dataset.root / r["file_name"]).read_bytes() for r in chosen}
    images = [{**r, "content": contents[r["file_name"]]} for r in chosen]
    url = (api_url or config["api"]["url"]).rstrip("/") + "/"
    server_url = (triton_url or config["triton"]["host_http_url"]).rstrip("/") + "/"
    model_name, version = config["triton"]["model_name"], str(config["triton"]["model_version"])
    context = machine_context()
    host = read_mapping(host_context) if host_context else None
    all_samples: list[RequestSample] = []
    rows: list[dict[str, Any]] = []

    async def run() -> dict[str, Any]:
        async with httpx.AsyncClient(
            base_url=server_url, timeout=timeout, trust_env=False
        ) as server:
            metadata = await server.get("v2")
            metadata.raise_for_status()
            model_response = await server.get(f"v2/models/{model_name}/config")
            model_response.raise_for_status()
            runtime = {
                "configured_image": config["triton"]["image"],
                "server": metadata.json(),
                "model_config": model_response.json(),
            }
            if any(g["kind"] != "KIND_CPU" for g in runtime["model_config"]["instance_group"]):
                raise ValueError("This load test requires CPU model instances")
            for count in counts:
                async with httpx.AsyncClient(
                    base_url=url,
                    timeout=timeout,
                    trust_env=False,
                    limits=httpx.Limits(max_connections=count, max_keepalive_connections=count),
                ) as client:
                    health = await client.get("health")
                    health.raise_for_status()
                    if health.json() != {
                        "status": "ok",
                        "model_name": model_name,
                        "model_version": version,
                    }:
                        raise ValueError("Wrapper health does not identify the selected model")
                    typer.echo(f"Workers={count}: warmup {preheat}")
                    warm_samples, _ = await run_phase(
                        client,
                        images[:preheat],
                        count,
                        "warmup",
                        artifacts.classes,
                        model_name,
                        version,
                    )
                    before = await triton_stats(server, model_name, version)
                    typer.echo(f"Workers={count}: measured {measured}")
                    samples, elapsed = await run_phase(
                        client,
                        images[preheat:],
                        count,
                        "measured",
                        artifacts.classes,
                        model_name,
                        version,
                    )
                    after = await triton_stats(server, model_name, version)
                    row = summarize(samples, elapsed)
                    row["warmup_errors"] = sum(not s.success for s in warm_samples)
                    row["triton_delta"] = counter_delta(before, after)
                    all_samples.extend(warm_samples + samples)
                    rows.append(row)
                    typer.echo(
                        f"Workers={count}: RPS={row['rps']:.2f}; errors={row['errors']}; "
                        f"p95={row['p95_ms']} ms"
                    )
            return runtime

    runtime = asyncio.run(run())
    passed = all(
        row["errors"] == row["warmup_errors"] == 0 and row["requests"] == measured for row in rows
    )
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "placement": placement,
        "client_environment": context,
        "host_environment": host,
        "source": {
            "bucket": artifacts.bucket,
            "model_prefix": artifacts.model_prefix,
            "data_version": artifacts.data_prefix,
            "checkpoint_sha256": artifacts.checkpoint_sha256,
            "test_annotations_sha256": sha256(artifacts.annotations["test"]),
        },
        "script_sha256": sha256(Path(__file__)),
        "model_name": model_name,
        "model_version": version,
        "api_url": url,
        "triton_url": server_url,
        "seed": chosen_seed,
        "warmup_requests": preheat,
        "measured_requests": measured,
        "triton": runtime,
        "results": rows,
        "passed": passed,
    }
    raw_path = PROJ_ROOT / settings["raw_file"]
    report_path = PROJ_ROOT / settings["report_file"]
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(RequestSample.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(asdict(s) for s in all_samples)
    report_path.with_suffix(".json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    report_path.write_text(markdown_report(report), encoding="utf-8")
    typer.echo(f"Saved {len(all_samples)} raw requests: {raw_path}; report: {report_path}")
    if not passed:
        raise ValueError("Load test contains request errors or an incomplete phase")
    return report


@app.command()
def main(
    config: Annotated[Path, typer.Argument(exists=True, readable=True)] = Path(
        "configs/serving.yaml"
    ),
    workers: Annotated[str | None, typer.Option(help="Comma-separated worker counts")] = None,
    requests: Annotated[int | None, typer.Option(min=1000)] = None,
    warmup: Annotated[int | None, typer.Option(min=1)] = None,
    seed: Annotated[int | None, typer.Option()] = None,
    api_url: Annotated[str | None, typer.Option()] = None,
    triton_url: Annotated[str | None, typer.Option()] = None,
    placement: Annotated[str, typer.Option()] = (
        "Клиент на хосте и сервисы Docker Compose на одной машине."
    ),
    host_context: Annotated[Path | None, typer.Option(exists=True, readable=True)] = None,
) -> None:
    try:
        load_test(
            config,
            workers=[int(n.strip()) for n in workers.split(",")] if workers else None,
            requests=requests,
            warmup=warmup,
            seed=seed,
            api_url=api_url,
            triton_url=triton_url,
            placement=placement,
            host_context=host_context,
        )
    except (ValueError, OSError, httpx.HTTPError) as error:
        typer.echo(f"Load test failed: {error}", err=True)
        raise typer.Exit(1) from error


if __name__ == "__main__":
    app()
