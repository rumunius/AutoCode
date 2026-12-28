"""
problem_build_all 工具 - 并发构建题目的所有标准二进制。

基于 ``compile_all`` 的有上限并发编译，一次性编译 gen/val/sol/brute
（以及存在的 checker/interactor），任一失败不影响其它源文件。
"""

from __future__ import annotations

import os

from pydantic import ValidationError

from .. import TEMPLATES_DIR
from ..utils.communication_runner import is_safe_stem, safe_resolve_under_root
from ..utils.compiler import (
    BuildSpec,
    CompileResult,
    compile_all,
    native_solution_options,
    resolve_effective_compiler,
    run_batch,
)
from ..utils.lang_runner import compile_or_prepare, infer_language_from_path
from ..utils.platform import get_exe_extension
from ..workflow import load_manifest, manifest_is_communication
from ..workflow.manifest import canonical_solution_source
from ..workflow.models import validate_executable_solution_language
from .base import Tool, ToolResult, input_schema_from_model
from .mixins import BuildToolMixin
from .schemas import ProblemBuildAllInput

# (相对源路径, include 目录相对名) —— include 目录用于解析 testlib.h
_STANDARD_SOURCES = (
    ("files/gen.cpp", "files"),
    ("files/val.cpp", "files"),
)
_STANDARD_PYTHON_SOURCES = (
    "solutions/sol.py",
    "solutions/brute.py",
)
_OPTIONAL_SOURCES = (
    ("files/checker.cpp", "files"),
    ("files/interactor.cpp", "files"),
    ("files/communicator.cpp", "files"),
)


class ProblemBuildAllTool(Tool, BuildToolMixin):
    """并发构建题目的所有标准二进制。"""

    @property
    def name(self) -> str:
        return "problem_build_all"

    @property
    def description(self) -> str:
        return """并发构建题目的所有标准二进制。

        一次性并发编译 gen.cpp / val.cpp / sol.cpp / brute.cpp（以及存在的 checker.cpp / interactor.cpp），
        基于 compile_all 的有上限并发编译。任一编译失败不会阻断其它源文件的编译。

        前置条件：
        1. 已运行 problem_create 创建题目目录
        """

    @property
    def input_schema(self) -> dict:
        return input_schema_from_model(ProblemBuildAllInput)

    async def execute(
        self,
        problem_dir: str,
        compiler: str | None = None,
        max_concurrent: int = 4,
        include_extra_dirs: list[str] | None = None,
    ) -> ToolResult:
        """并发构建所有标准源文件。"""
        if not os.path.isdir(problem_dir):
            return ToolResult.fail(f"problem_dir not found: {problem_dir}")

        try:
            manifest = load_manifest(problem_dir)
        except (ValidationError, OSError, ValueError) as exc:
            return ToolResult.fail(f"invalid or unreadable manifest.json: {exc}")
        try:
            effective_compiler = resolve_effective_compiler(compiler, manifest)
        except ValueError as exc:
            return ToolResult.fail(f"invalid compiler: {exc}")

        extra = [d if os.path.isabs(d) else os.path.join(problem_dir, d) for d in (include_extra_dirs or [])]
        if os.path.isdir(TEMPLATES_DIR):
            extra.append(TEMPLATES_DIR)

        is_grader_linked = (
            manifest is not None
            and manifest_is_communication(manifest)
            and manifest.protocol is not None
            and manifest.protocol.mode == "grader_linked"
        )
        grader_rel: str | None = None
        grader_inc_dirs: list[str] = []
        if is_grader_linked and manifest is not None and manifest.protocol is not None:
            grader_rel = manifest.protocol.grader_file or "files/grader.cpp"
            resolved_grader = safe_resolve_under_root(problem_dir, grader_rel)
            if resolved_grader is None:
                return ToolResult.fail(
                    f"grader_file path escapes problem_dir: {grader_rel}"
                )
            if not os.path.isfile(resolved_grader):
                return ToolResult.fail(
                    f"grader_linked communication problem requires {grader_rel}"
                )
            files_dir = os.path.join(problem_dir, "files")
            if os.path.isdir(files_dir):
                grader_inc_dirs.append(files_dir)
            if manifest.protocol.header_file:
                resolved_hdr = safe_resolve_under_root(problem_dir, manifest.protocol.header_file)
                if resolved_hdr is None:
                    return ToolResult.fail(
                        f"header_file path escapes problem_dir: {manifest.protocol.header_file}"
                    )
                hdr_dir = os.path.dirname(resolved_hdr)
                if hdr_dir and os.path.isdir(hdr_dir) and hdr_dir not in grader_inc_dirs:
                    grader_inc_dirs.append(hdr_dir)

        def _norm_rel(raw: str) -> str:
            return os.path.normpath(raw.replace("\\", "/")).replace("\\", "/")

        primary_sources = {
            canonical_solution_source(problem_dir, "sol", manifest): "sol",
            canonical_solution_source(problem_dir, "brute", manifest): "brute",
        }
        # (rel_path, include_rel_dir, is_solution)
        candidate_sources: list[tuple[str, str, bool]] = [
            (_norm_rel(rel), inc, _norm_rel(rel).startswith("solutions/"))
            for rel, inc in list(_STANDARD_SOURCES) + list(_OPTIONAL_SOURCES)
        ]
        candidate_sources.extend(
            (rel, os.path.dirname(rel) or "solutions", True) for rel in primary_sources
        )
        seen_rels = {rel for rel, _, _ in candidate_sources}

        if manifest is not None and manifest.protocol is not None:
            if manifest.protocol.communicator_file:
                comm_rel = _norm_rel(manifest.protocol.communicator_file)
                if safe_resolve_under_root(problem_dir, comm_rel) is None:
                    return ToolResult.fail(
                        f"communicator_file path escapes problem_dir: {manifest.protocol.communicator_file}"
                    )
                if comm_rel not in seen_rels:
                    candidate_sources.append((comm_rel, os.path.dirname(comm_rel) or "files", False))
                    seen_rels.add(comm_rel)
            for part_name in manifest.protocol.participant_solutions:
                if not is_safe_stem(part_name):
                    return ToolResult.fail(
                        f"invalid participant_solutions stem: {part_name!r}"
                    )
                part_entry = next((entry for entry in manifest.solutions if entry.name == part_name), None)
                part_rel = _norm_rel(part_entry.path if part_entry else f"solutions/{part_name}.cpp")
                if part_rel not in seen_rels:
                    candidate_sources.append((part_rel, "solutions", True))
                    seen_rels.add(part_rel)

        python_candidates: list[str] = []
        seen_py_rels: set[str] = set()
        for py_rel in _STANDARD_PYTHON_SOURCES:
            norm_py = _norm_rel(py_rel)
            if norm_py not in seen_py_rels:
                python_candidates.append(norm_py)
                seen_py_rels.add(norm_py)

        if manifest is not None:
            for sol_entry in manifest.solutions:
                try:
                    sol_lang = validate_executable_solution_language(sol_entry)
                except ValueError as exc:
                    return ToolResult.fail(f"invalid manifest solution language: {exc}")
                sol_rel = _norm_rel(sol_entry.path)
                if safe_resolve_under_root(problem_dir, sol_rel) is None:
                    return ToolResult.fail(
                        f"manifest solution path escapes problem_dir: {sol_entry.path}"
                    )
                inferred_lang = infer_language_from_path(sol_rel)
                if sol_lang == "python" or inferred_lang == "python":
                    if sol_rel not in seen_py_rels:
                        python_candidates.append(sol_rel)
                        seen_py_rels.add(sol_rel)
                    continue
                if sol_rel not in seen_rels and inferred_lang in {"c", "cpp"}:
                    candidate_sources.append((sol_rel, os.path.dirname(sol_rel) or "solutions", True))
                    seen_rels.add(sol_rel)

        specs: list[BuildSpec] = []
        python_targets: list[tuple[str, str]] = []
        discovered: list[str] = []
        exe_ext = get_exe_extension()
        binary_sources: dict[str, str] = {}
        for rel, inc, is_solution in candidate_sources:
            src_path = safe_resolve_under_root(problem_dir, rel)
            if src_path is None:
                return ToolResult.fail(f"source path escapes problem_dir: {rel}")
            if os.path.isfile(src_path):
                include_dirs = [os.path.join(problem_dir, inc)] + extra
                extra_sources: list[str] | None = None
                c_source = is_solution and infer_language_from_path(rel) == "c"
                if c_source and is_grader_linked:
                    return ToolResult.fail("C solutions require a process-based protocol with the built-in C++ grader scaffold")
                target_compiler, std = (
                    native_solution_options(rel, manifest) if c_source else (effective_compiler, "c++20")
                )
                primary = primary_sources.get(rel)
                bin_rel = (
                    f"solutions/{primary}{exe_ext}"
                    if c_source and primary
                    else f"{os.path.splitext(rel)[0]}{exe_ext}"
                )
                binary_key = os.path.normcase(bin_rel)
                if binary_key in binary_sources:
                    return ToolResult.fail(
                        f"Sources {binary_sources[binary_key]} and {rel} share binary output {bin_rel}"
                    )
                binary_sources[binary_key] = rel
                if is_grader_linked and grader_rel and is_solution:
                    for gi in grader_inc_dirs:
                        if gi not in include_dirs:
                            include_dirs.append(gi)
                    extra_sources = [grader_rel]
                specs.append(
                    BuildSpec(
                        source=rel,
                        binary=bin_rel,
                        include_dirs=include_dirs,
                        extra_sources=extra_sources,
                        compiler=target_compiler,
                        std=std,
                    )
                )
                discovered.append(rel)

        for py_rel in python_candidates:
            py_abs = safe_resolve_under_root(problem_dir, py_rel)
            if py_abs is None:
                return ToolResult.fail(f"source path escapes problem_dir: {py_rel}")
            if os.path.isfile(py_abs):
                python_targets.append((py_rel, py_abs))
                discovered.append(py_rel)

        if not specs and not python_targets:
            return ToolResult.fail(
                "No compilable sources found (gen/val/sol/brute/checker/interactor/communicator)",
                discovered=[],
            )

        for spec in specs:
            assert spec.binary is not None
            bin_rel = spec.binary
            old_bin = safe_resolve_under_root(problem_dir, bin_rel)
            if old_bin is None:
                return ToolResult.fail(f"binary output path escapes problem_dir: {bin_rel}")
            if os.path.isfile(old_bin):
                try:
                    os.remove(old_bin)
                except OSError:
                    pass

        concurrency = max(1, max_concurrent)
        results: dict[str, CompileResult] = {}
        if specs:
            results.update(await compile_all(problem_dir, specs, max_concurrent=concurrency))
        if python_targets:
            async def _check_py(item: tuple[str, str]) -> tuple[str, CompileResult]:
                rel_path, abs_path = item
                res = await compile_or_prepare(abs_path, language="python")
                return rel_path, res

            py_checked = await run_batch(python_targets, _check_py, limit=concurrency)
            for rel_path, res in py_checked:
                results[rel_path] = res

        compiled: dict[str, str | None] = {}
        failures: dict[str, str] = {}
        for rel, result in results.items():
            if result.success:
                compiled[rel] = result.binary_path
            else:
                failures[rel] = result.error or result.stderr or "compile failed"

        if failures:
            return ToolResult.fail(
                f"{len(failures)} source(s) failed to compile",
                compiled=compiled,
                failures=failures,
                discovered=discovered,
            )
        return ToolResult.ok(
            compiled=compiled,
            failures=failures,
            discovered=discovered,
            message="All sources compiled successfully",
        )
