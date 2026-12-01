"""Check worker concurrency, warmup isolation and load-test accounting."""

from __future__ import annotations

import asyncio
import unittest
from collections import defaultdict

import httpx
from typer.testing import CliRunner

from ai_project.load_test import RequestSample, app, counter_delta, run_phase, summarize


class LoadTestTests(unittest.TestCase):
    def test_workers_are_concurrent_but_requests_within_each_worker_are_sequential(self) -> None:
        images = [
            {
                "file_name": f"{i}.png",
                "label": 0,
                "content": f"original-image-{i}!".encode(),
                "sha256": str(i),
            }
            for i in range(10)
        ]
        active = defaultdict(int)
        maximum = defaultdict(int)
        total_active = 0
        maximum_total = 0
        received = []

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal total_active, maximum_total
            self.assertEqual(str(request.url), "http://api/predict")
            content = await request.aread()
            index = next(i for i in range(10) if f"original-image-{i}!".encode() in content)
            worker_id = index % 2
            active[worker_id] += 1
            maximum[worker_id] = max(maximum[worker_id], active[worker_id])
            total_active += 1
            maximum_total = max(maximum_total, total_active)
            received.append(index)
            await asyncio.sleep(0.002)
            active[worker_id] -= 1
            total_active -= 1
            if index == 3:
                return httpx.Response(503, json={"detail": "not ready"})
            return httpx.Response(
                200,
                json={
                    "class_id": 0,
                    "class_name": "cat",
                    "probabilities": [0.8, 0.2],
                    "model_name": "cnn",
                    "model_version": "1",
                },
            )

        async def run() -> tuple:
            async with httpx.AsyncClient(
                base_url="http://api/", transport=httpx.MockTransport(handler)
            ) as client:
                return await run_phase(client, images, 2, "measured", ["cat", "dog"], "cnn", "1")

        samples, duration = asyncio.run(run())
        self.assertEqual(sorted(received), list(range(10)))
        self.assertEqual(dict(maximum), {0: 1, 1: 1})
        self.assertEqual(maximum_total, 2)
        self.assertEqual([s.request_index for s in samples], list(range(10)))
        self.assertEqual(samples[3].status_code, 503)
        self.assertFalse(samples[3].success)
        self.assertIn("503", samples[3].error)
        self.assertTrue(all(s.elapsed_ms > 0 for s in samples))
        self.assertGreater(duration, 0)
        self.assertEqual(summarize(samples, duration)["errors"], 1)

    def test_warmup_and_failures_are_excluded_from_latency_and_rps_counts(self) -> None:
        def sample(duration: float, success: bool, phase: str = "measured") -> RequestSample:
            return RequestSample(
                2,
                phase,
                0,
                0,
                "test.png",
                "sha",
                duration,
                200 if success else 500,
                success,
                "" if success else "error",
            )

        summary = summarize([sample(10, True), sample(30, True), sample(100, False)], 2)
        self.assertEqual(summary["requests"], 3)
        self.assertEqual(summary["successful_requests"], 2)
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["rps"], 1)
        self.assertEqual(summary["mean_ms"], 20)
        self.assertEqual(summary["median_ms"], 20)
        self.assertEqual(summary["p90_ms"], 28)
        self.assertEqual(summary["p95_ms"], 29)
        with self.assertRaisesRegex(ValueError, "measured requests"):
            summarize([sample(1000, True, "warmup"), sample(10, True)], 1)
        all_errors = summarize([sample(100, False)], 1)
        self.assertEqual(all_errors["rps"], 0)
        self.assertIsNone(all_errors["p95_ms"])

    def test_triton_counters_use_phase_deltas_instead_of_lifetime_totals(self) -> None:
        def snapshot(requests: int, executions: int, queue: int, infer: int) -> dict:
            return {
                "execution_count": executions,
                "inference_count": requests,
                "inference_stats": {
                    "success": {"count": requests},
                    "queue": {"ns": queue},
                    "compute_infer": {"ns": infer},
                },
            }

        result = counter_delta(
            snapshot(200, 150, 100000000, 300000000), snapshot(300, 200, 200000000, 500000000)
        )
        self.assertEqual(result["inferences"], 100)
        self.assertEqual(result["executions"], 50)
        self.assertEqual(result["average_batch_size"], 2)
        self.assertEqual(result["mean_queue_ms"], 1)
        self.assertEqual(result["mean_compute_infer_ms"], 2)

    def test_cli_rejects_fewer_than_1000_measured_requests(self) -> None:
        result = CliRunner().invoke(app, ["--requests", "999"])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("1000", result.output)


if __name__ == "__main__":
    unittest.main()
