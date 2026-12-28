"""Regression tests for ISO C solutions through the native judge and MCP workflow."""

from __future__ import annotations

import shutil
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from autocode_mcp import server
from autocode_mcp.tools.audit import ProblemAuditTool
from autocode_mcp.tools.problem_pack import ProblemPackPolygonTool
from autocode_mcp.tools.stress_test import run_ub_differential_probe
from autocode_mcp.tools.test_verify import ProblemVerifyTestsTool
from autocode_mcp.utils.coverage import run_solution_coverage
from autocode_mcp.utils.lang_runner import compile_or_prepare, infer_language_from_path, run_source
from autocode_mcp.workflow import (
    default_manifest,
    load_manifest,
    load_workflow_state,
    save_manifest,
)
from autocode_mcp.workflow.models import SolutionEntry

C_SOL = r"""
#include <stdio.h>

int main(void) {
    int n;
    if (scanf("%d", &n) != 1) return 1;
    printf("%d\n", 2 * n);
    return 0;
}
"""

CPP_GEN = r"""
#include <cstdlib>
#include <iostream>
int main(int argc, char** argv) {
    std::cout << (argc > 1 ? std::atoi(argv[1]) % 29 + 1 : 1) << '\n';
}
"""

CPP_VAL = """
#include <iostream>
int main() {
    int n;
    return (std::cin >> n) && n > 0 ? 0 : 1;
}
"""

C_REQUIRED = pytest.mark.skipif(
    not any(shutil.which(driver) for driver in ("gcc", "clang", "cc")),
    reason="C compiler not available",
)


@C_REQUIRED
@pytest.mark.parametrize(("standard", "version"), [("c99", 199901), ("c11", 201112)])
async def test_iso_c_standard_and_math_linkage(tmp_path: Path, standard: str, version: int):
    src = tmp_path / "square root.c"
    src.write_text(
        f"#if __STDC_VERSION__ != {version}L\n#error incorrect C standard\n#endif\n"
        "#include <math.h>\n#include <stdio.h>\n"
        'int main(void) { double n; if (scanf("%lf", &n) != 1) return 1; '
        'printf("%.0f\\n", sqrt(n)); return 0; }\n',
        encoding="utf-8",
    )
    assert infer_language_from_path(src) == "c"
    assert infer_language_from_path("legacy.C") == "cpp"
    built = await compile_or_prepare(str(src), std=standard)
    assert built.success and built.binary_path, built.stderr or built.error
    result = await run_source(built.binary_path, "49\r\n", language="c")
    assert result.success and result.stdout.strip() == "7", result.error
    other_standard = "c11" if standard == "c99" else "c99"
    rejected = await compile_or_prepare(str(src), std=other_standard)
    assert not rejected.success
    assert "incorrect C standard" in rejected.stderr


@C_REQUIRED
@pytest.mark.skipif(not shutil.which("g++"), reason="C++ compiler not available for support tools")
async def test_c_problem_creation_build_stress_verify_and_export(tmp_path: Path):
    problem_path = tmp_path / "C mixed workflow"
    problem_dir = str(problem_path)
    server.register_all_tools()

    async def call(tool: str, **values):
        response = await server.call_tool(tool, {"problem_dir": problem_dir, **values})
        assert not response.isError, response.structuredContent
        return response.structuredContent["data"]

    created = await call("problem_create", problem_name="Double", solution_language="c", c_standard="c99")
    assert created["c_standard"] == "c99" and created["c_compiler_info"]["available"]
    manifest = load_manifest(problem_dir)
    assert manifest is not None
    manifest.solutions.extend([
        SolutionEntry(name="wrong_off_by_one", role="wrong", path="solutions/wrong_off_by_one.c",
                      language="c", expected_verdict="WA"),
        SolutionEntry(name="reference", role="reference", path="solutions/reference.cpp", language="cpp"),
    ])
    manifest.quality_gates.require_limit_semantics = False
    manifest.quality_gates.require_validation_passed = False
    manifest.quality_gates.min_limit_case_ratio = 0
    save_manifest(problem_dir, manifest)

    main = await call("solution_build", solution_type="sol", code=C_SOL)
    assert main["language"] == "c"
    assert Path(main["standard_source_path"]) == problem_path / "solutions" / "sol.c"
    await call("solution_build", solution_type="brute", code=C_SOL)
    assert load_workflow_state(problem_dir)["sol_built"]
    assert load_workflow_state(problem_dir)["brute_built"]
    run = await call("solution_run", solution_type="sol", input_data="21\n")
    assert run["language"] == "c"
    assert run["stdout"].strip() == "42"

    await call("solution_analyze", claimed_complexity="O(1)")
    await call("solution_audit_std", claimed_complexity="O(1)")
    await call("solution_audit_brute", std_complexity="O(1)")
    # Batch build must keep the standard native binary names for judging and compile C++ helpers.
    (problem_path / "files" / "gen.cpp").write_text(CPP_GEN, encoding="utf-8")
    (problem_path / "files" / "val.cpp").write_text(CPP_VAL, encoding="utf-8")
    (problem_path / "solutions" / "reference.cpp").write_text(
        '#include <iostream>\nint main() { int n; if (std::cin >> n) std::cout << (2*n) << "\\n"; }\n',
        encoding="utf-8",
    )
    built = await call("problem_build_all")
    assert set(built["compiled"]) == {
        "solutions/sol.c", "solutions/brute.c", "solutions/reference.cpp", "files/gen.cpp", "files/val.cpp",
    }

    await call("validator_build", code=CPP_VAL, test_cases=[
        {"input": "1\n", "expected_valid": True}, {"input": "0\n", "expected_valid": False},
    ])
    await call("generator_build", code=CPP_GEN, enable_semantic_check=False)
    await call("stress_test_run", trials=2, types=["1"], concurrency_limit=1)
    generated = await call("problem_generate_tests", test_count=2)
    assert generated["generated_tests"]

    source = problem_path / "solutions" / "wrong_off_by_one.c"
    source.write_text(C_SOL.replace("2 * n", "2 * n + 1"), encoding="utf-8")
    verified = await ProblemVerifyTestsTool().execute(
        problem_dir, verify_types=["file_count", "no_empty", "answer_consistency", "validator", "wrong_solution_kill"],
        enable_limit_ratio=False,
    )
    assert verified.success, verified.data
    kill = verified.data["results"]["wrong_solution_kill"]["details"][0]
    assert kill["auto_compiled"] and kill["killed"] and kill["killing_verdict"] == "WA"

    packed = await ProblemPackPolygonTool().execute(problem_dir)
    assert packed.success, (packed.error, packed.data)
    tree = ET.parse(problem_path / "problem.xml")
    entries = {entry.find("source").get("path"): entry.get("tag") for entry in tree.findall(".//solutions/solution")}
    assert entries["solutions/sol.c"] == "main"
    assert entries["solutions/brute.c"] == "accepted"
    assert entries["solutions/wrong_off_by_one.c"] == "wrong-answer"
    exported = problem_path / "exports" / "polygon"
    assert (exported / "solutions" / "sol.c").is_file()
    before = {p.relative_to(exported) for p in exported.rglob("*")}
    audit = await ProblemAuditTool().execute(
        str(exported), standalone=True, layout="polygon", include_difficulty=False,
    )
    for signal in ("answer_consistency", "wrong_solution_kill"):
        assert audit.data["quality_signals"][signal]["executed"], audit.data
        assert audit.data["quality_signals"][signal]["passed"], audit.data
    assert {p.relative_to(exported) for p in exported.rglob("*")} == before

    await call("file_save", path="sol.c", content=C_SOL + "\n/* updated */\n")
    state = load_workflow_state(problem_dir)
    assert not state["sol_built"] and state["brute_built"]
    assert not state["stress_passed"]

    await call("solution_build", solution_type="sol", source_path="solutions/sol.c")
    assert load_workflow_state(problem_dir)["sol_built"]
    manifest.c_standard = "c11"
    save_manifest(problem_dir, manifest)
    changed_standard = load_workflow_state(problem_dir)
    assert not changed_standard["sol_built"] and not changed_standard["brute_built"]


@C_REQUIRED
async def test_c_coverage_and_ub_probe_use_manifest_standard(tmp_path: Path):
    solutions = tmp_path / "solutions"
    solutions.mkdir()
    tests = tmp_path / "tests"
    tests.mkdir()
    src = solutions / "sol.c"
    src.write_text(
        "#if __STDC_VERSION__ != 199901L\n#error expected C99\n#endif\n" + C_SOL,
        encoding="utf-8",
    )
    (tests / "01.in").write_text("5\n", encoding="utf-8")
    (tests / "01.ans").write_text("10\n", encoding="utf-8")
    manifest = default_manifest("C audit", solution_language="c", c_standard="c99")
    ub = await run_ub_differential_probe(src, ["5\n"], manifest=manifest, enable_msan=False)
    assert ub["executed"] and ub["passed"], ub
    assert "primary_O0" in ub["profiles_compiled"] and "primary_O2" in ub["profiles_compiled"]

    coverage = await run_solution_coverage(
        problem_dir=str(tmp_path), tests_dir=str(tests), sol_name="sol", answer_ext=".ans",
        manifest=manifest, timeout=5,
    )
    if coverage["skipped"] and "Host coverage tools unavailable" in coverage["reason"]:
        pytest.skip("gcov or LLVM coverage tools not available")
    assert coverage["status"] == "ok", coverage
    assert coverage["tests_executed"] == 1
    assert coverage["line_coverage"] > 0


