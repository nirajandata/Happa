#!/usr/bin/env python3

import json
import pathlib
import subprocess
import sys


def run_benchmark(executable: pathlib.Path, output: pathlib.Path) -> None:
    subprocess.run(
        [
            str(executable),
            "--benchmark_repetitions=5",
            "--benchmark_min_time=0.1s",
            "--benchmark_report_aggregates_only=true",
            f"--benchmark_out={output}",
            "--benchmark_out_format=json",
        ],
        check=True,
    )


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: run_benchmarks.py <build-directory> <output-directory>")
        return 2

    build = pathlib.Path(sys.argv[1])
    output = pathlib.Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)

    benchmarks = [
        ("Happa_Benchmark", "matrix"),
        ("happa_vector_bench", "vector"),
        ("Happa_Numerics_Benchmark", "numerics"),
    ]
    for executable_name, output_name in benchmarks:
        executable = build / executable_name
        if executable.exists():
            run_benchmark(executable, output / f"{output_name}.json")
            with (output / f"{output_name}.json").open("r", encoding="utf-8") as source:
                json.load(source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
