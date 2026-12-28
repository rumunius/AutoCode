import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from autocode_mcp.utils import scale_sampler
from autocode_mcp.utils.scale_sampler import MultiScaleSampler


def test_compute_scale_points_large() -> None:
    pts = MultiScaleSampler.compute_scale_points(100000, "O(n log n)")
    assert len(pts) == 5
    assert pts == [2000, 5000, 10000, 30000, 100000]
    for i in range(len(pts) - 1):
        assert pts[i] < pts[i + 1]


def test_compute_scale_points_medium() -> None:
    pts = MultiScaleSampler.compute_scale_points(500, "O(n^3)")
    assert len(pts) >= 4
    assert pts[-1] == 500
    for i in range(len(pts) - 1):
        assert pts[i] < pts[i + 1]


def test_compute_scale_points_small_exponential() -> None:
    pts = MultiScaleSampler.compute_scale_points(20, "O(2^n)")
    assert len(pts) == 5
    assert pts == [16, 17, 18, 19, 20]
    for i in range(len(pts) - 1):
        assert pts[i] < pts[i + 1]


def test_compute_scale_points_tiny_boundary() -> None:
    pts = MultiScaleSampler.compute_scale_points(3, "O(2^n)")
    assert pts == [1, 2, 3]
    assert MultiScaleSampler.compute_scale_points(0, "O(n)") == []
    assert MultiScaleSampler.compute_scale_points(1, "O(n)") == [1]
    assert MultiScaleSampler.compute_scale_points(15, "O(1)") == [3, 6, 9, 12, 15]
    assert MultiScaleSampler.compute_scale_points(4, "O(n)") == [1, 2, 3, 4]


def test_format_generator_command_default() -> None:
    cmd = MultiScaleSampler.format_generator_command("gen.exe", 5000, 42)
    assert cmd == ["gen.exe", "42", "2", "5000", "5000", "1", "1"]


def test_format_generator_command_template() -> None:
    cmd = MultiScaleSampler.format_generator_command(
        "gen.exe",
        5000,
        42,
        template="-n {n} --seed {seed} -m {m}",
        extra_vars={"m": 10000},
    )
    assert cmd == ["gen.exe", "-n", "5000", "--seed", "42", "-m", "10000"]


def test_format_generator_command_extra_vars_custom_type_and_n_max() -> None:
    cmd = MultiScaleSampler.format_generator_command(
        "gen.exe",
        5000,
        42,
        extra_vars={"type": "3", "n_max": 8000},
    )
    assert cmd == ["gen.exe", "42", "3", "5000", "8000", "1", "1"]


def test_scale_generator_receives_quoted_arguments(tmp_path: Path) -> None:
    path = r"C:\Test Data\input.txt"
    cmd = MultiScaleSampler.format_generator_command(
        sys.executable,
        5000,
        42,
        template=r'''"seed {seed}" "C:\Test Data\input.txt" {tag}''',
        extra_vars={"tag": "two words"},
    )
    out_file = tmp_path / "argv.json"
    MultiScaleSampler.generate_scale_input_file(
        [cmd[0], "-c", "import json, sys; print(json.dumps(sys.argv[1:]))", *cmd[1:]],
        str(out_file),
    )
    assert json.loads(out_file.read_bytes()) == ["seed 42", path, "two words"]


def test_generate_scale_input_file(tmp_path: os.PathLike[str]) -> None:
    out_file = os.path.join(str(tmp_path), "test_scale.in")
    cmd = [sys.executable, "-c", "import sys; print(' '.join(sys.argv[1:]))", "10", "20", "30"]
    MultiScaleSampler.generate_scale_input_file(cmd, out_file)
    assert os.path.isfile(out_file)
    with open(out_file, encoding="utf-8") as f:
        content = f.read().strip()
    assert content == "10 20 30"


def test_generate_scale_input_file_failure(tmp_path: os.PathLike[str]) -> None:
    out_file = os.path.join(str(tmp_path), "test_fail.in")
    cmd = [sys.executable, "-c", "import sys; sys.exit(1)"]
    with pytest.raises(RuntimeError) as exc_info:
        MultiScaleSampler.generate_scale_input_file(cmd, out_file)
    assert "exit code 1" in str(exc_info.value)


def test_generate_scale_input_file_stops_at_output_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scale_sampler, "_MAX_SCALE_GEN_BYTES", 1024)
    out_file = tmp_path / "scale.in"
    out_file.write_bytes(b"previous\n")
    cmd = [sys.executable, "-c", "import os, time; os.write(1, b'x' * 1025); time.sleep(10)"]
    with pytest.raises(RuntimeError, match="output exceeded 1024 bytes"):
        MultiScaleSampler.generate_scale_input_file(cmd, str(out_file), timeout_sec=4)
    assert out_file.read_bytes() == b"previous\n"
    assert list(tmp_path.iterdir()) == [out_file]


def test_generate_scale_input_file_cleans_up_on_timeout(tmp_path: Path) -> None:
    cmd = [sys.executable, "-c", "import time; time.sleep(10)"]
    with pytest.raises(subprocess.TimeoutExpired):
        MultiScaleSampler.generate_scale_input_file(cmd, str(tmp_path / "scale.in"), timeout_sec=0.25)
    assert not list(tmp_path.iterdir())


def test_compute_scale_points_log_and_exponential_modes() -> None:
    log_pts = MultiScaleSampler.compute_scale_points(10**18, "O(log n)", scale_mode="log")
    assert len(log_pts) == 5
    assert log_pts[-1] == 10**18
    assert log_pts[0] < 10**6
    for i in range(len(log_pts) - 1):
        assert log_pts[i] < log_pts[i + 1]

    exp_pts = MultiScaleSampler.compute_scale_points(20, "O(2^n)", scale_mode="exponential")
    assert exp_pts == [12, 14, 16, 18, 20]


def test_format_generator_command_dominant_var_t_and_template() -> None:
    cmd_default = MultiScaleSampler.format_generator_command(
        "gen.exe", 5000, 42, extra_vars={"n_min": 10**9, "n_max": 10**9}, dominant_var="T"
    )
    assert cmd_default == ["gen.exe", "42", "2", "1000000000", "1000000000", "5000", "5000"]

    cmd_tpl = MultiScaleSampler.format_generator_command(
        "gen.exe",
        250,
        42,
        template="{seed} 4 1000000000 1000000000 100000 100000 k={k}",
        dominant_var="k",
    )
    assert cmd_tpl == ["gen.exe", "42", "4", "1000000000", "1000000000", "100000", "100000", "k=250"]
