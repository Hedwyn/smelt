"""
Defines a distutils compiler based on Zig.

@date: 27.05.2025
@author: Baptiste Pestourie
"""

from __future__ import annotations

import contextlib
import logging
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import warnings
from collections.abc import Callable, Iterable
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final

from distutils.compilers.C.errors import CompileError
from distutils.compilers.C.unix import Compiler
from setuptools import Extension

from smelt.own_python import TargetPythonHeaders
from smelt.process import call_command
from smelt.utils import (
    ImportPath,
    PathExists,
    PathSolver,
    SmeltError,
    assert_path_exists,
    get_extension_suffix,
    path_exists,
)

if TYPE_CHECKING:
    from os import PathLike

_SMELT_ROOT: Final[str] = os.path.dirname(__file__)
PYCONFIG_PATH: Final[str] = os.path.join(_SMELT_ROOT, "pyconfig")

_logger = logging.getLogger(__name__)

# MSVC (cl.exe) optimization-level flags, mapped to their zig/clang equivalent.
_MSVC_OPT_LEVELS: Final[dict[str, str]] = {
    "/Od": "-O0",
    "/O1": "-O1",
    "/O2": "-O2",
    "/Ox": "-O3",
}


def sanity_msvc_flags(flags: Iterable[str]) -> list[str]:
    """
    Strip or translate MSVC-style (`/`-prefixed) compiler flags out of a flag list.

    Smelt standardizes on Zig as its single, cross-platform compiler interface:
    every extension is built through `zig cc`, a clang/GNU-style driver, on every
    host platform, Windows included. Some backends we shell out to (e.g. mypyc's
    `mypycify`) pick their compiler flags by calling distutils'
    `ccompiler.new_compiler()`, which selects flags based on the *host platform*
    rather than the compiler actually in use, so on Windows they hand back
    MSVC-flavored flags (`/O2`, `/DEBUG:FULL`, `/wd4102`, ...) regardless of the
    fact that zig, not cl.exe, will consume them.

    `zig cc` doesn't recognize `/`-prefixed arguments as flags at all: it parses
    them as positional input files, so a flag like `/O2` fails the build with an
    "unknown file" error instead of being silently ignored. This helper closes
    that gap: known MSVC flags are translated to their zig/clang equivalent,
    and unrecognized MSVC-only flags (warning suppression, runtime linkage,
    debug format, ...) are dropped rather than left to break the build.

    Parameters
    ----------
    flags: Iterable[str]
        Raw compiler flags, as produced by an upstream backend.

    Returns
    -------
    list[str]
        `flags` with every MSVC-style entry translated or removed. Flags not
        starting with `/` (already zig/clang-compatible) pass through unchanged.
    """
    sanitized: list[str] = []
    for flag in flags:
        if not flag.startswith("/"):
            sanitized.append(flag)
        elif flag in _MSVC_OPT_LEVELS:
            sanitized.append(_MSVC_OPT_LEVELS[flag])
        elif flag.startswith("/D"):
            sanitized.append("-D" + flag[2:])
        elif flag.startswith("/I"):
            sanitized.append("-I" + flag[2:])
        # else: MSVC-only flag (e.g. /DEBUG:*, /wd####, /W3, /MD, /GX) with no
        # zig/clang equivalent needed for a shared-library build: drop it.
    return sanitized


def _zig_shared_lib_name(name: str) -> str:
    """
    Name of the shared library `zig build-lib --name {name}` (or `zig build`
    building a matching target) produces on the current host platform.
    """
    system = platform.system()
    if system == "Windows":
        return f"{name}.dll"
    if system == "Darwin":
        return f"lib{name}.dylib"
    return f"lib{name}.so"


class SupportedPlatforms(StrEnum):
    """
    All the target platforms supported from cross-compilation.
    Value of the enum corresponds the platform name as expected by Zig compiler.
    """

    # TODO: parametrize OS
    AARCH64_LINUX = "aarch64-linux"
    ARMV7L_LINUX = "arm-linux-gnueabihf"
    X86_64_LINUX = "x86_64-linux"
    # TODO: add more

    def get_triple_name(self) -> str:
        """
        Returns the "triple" platform name <arch>-<os>-<libc>
        as used by Python for this target.
        Note: automatically assumed libc here, as there's no support currently for other options.
        """
        # Note: Python can be built for multiple LibCs:
        # gnu, musl, android...
        # Currently hard-coding LibC, which would be the choices for 95%+ projects
        # out there. Other libC might be considered later
        if self == SupportedPlatforms.ARMV7L_LINUX:
            return self.value
        return self.value + "-gnu"

    @classmethod
    def from_triple(cls, triple: str) -> SupportedPlatforms:
        """
        Reverse of `get_triple_name`: the member whose GNU triple matches `triple` --
        the vocabulary `smelt.own_python`/`smelt.dist`'s own target strings use (e.g.
        `own_python_target`), for a caller that only has that string and needs the
        narrower, Zig-target-spelled enum this compiler's own primitives take.

        Raises `SmeltError` for a triple outside today's supported members (e.g. a
        musl or Windows/macOS target): cross-compiling smelt's own extensions
        (`run_backend`) does not extend there yet, unlike interpreter/wheel targeting
        elsewhere in the codebase.
        """
        for member in cls:
            if member.get_triple_name() == triple:
                return member
        raise SmeltError(
            f"{triple!r} is not a target run_backend can cross-compile extensions for "
            f"yet (supported: {[m.get_triple_name() for m in cls]})"
        )


class ZigCompiler(Compiler):
    """
    Base class for zig compiler.
    Sets the C/C++ compiler exe to zig cc and zig c++ and
    add .zig files to the list of accepted extensions.
    """

    zig_base_path: ClassVar[list[str]] = [sys.executable, "-m", "ziglang"]
    # Expanding to add .zig files
    src_extensions: ClassVar[list[str]] = Compiler.src_extensions + [".zig"]

    executables: ClassVar[dict[str, list[str] | None]] = {
        "preprocessor": None,
        "compiler": [*zig_base_path, "cc"],
        "compiler_so": [*zig_base_path, "cc"],
        "compiler_cxx": [*zig_base_path, "c++"],
        "compiler_so_cxx": [*zig_base_path, "c++"],
        "linker_so": [*zig_base_path, "cc", "-shared"],
        "linker_so_cxx": [*zig_base_path, "c++", "-shared"],
        "linker_exe": [*zig_base_path, "cc"],
        "linker_exe_cxx": [*zig_base_path, "c++", "-shared"],
        "archiver": ["ar", "-cr"],
        "ranlib": None,
    }

    #: Name under which a `.zig` source imports the Python C-API: `@import("python")`.
    PYTHON_MODULE_NAME: ClassVar[str] = "python"

    def _compile(
        self,
        obj: str,
        src: str,
        ext: str,
        cc_args: list[str],
        extra_postargs: list[str],
        pp_opts: list[str],
    ) -> None:
        if ext != ".zig":
            # distutils leaves `_compile` unannotated: pin its signature here.
            compile_c: Callable[[str, str, str, list[str], list[str], list[str]], None] = (
                super()._compile
            )
            compile_c(obj, src, ext, cc_args, extra_postargs, pp_opts)
            return
        self._compile_zig(obj, src, cc_args, pp_opts)

    def _compile_zig(self, obj: str, src: str, cc_args: list[str], pp_opts: list[str]) -> None:
        """
        Compiles a single `.zig` source into the object file `obj`.

        Zig (since 0.17) has no `@cImport`: C headers must be translated to Zig ahead of
        time and handed to the compilation as a module. `Python.h` is translated here
        with the extension's own preprocessor options (`-I`/`-D`/`-U`, i.e. its
        include dirs and `define_macros`), and the result is exposed to `src` as
        `@import("python")`. Macros that a C extension would `#define` before
        including `Python.h` (e.g. `Py_LIMITED_API`) therefore go in the extension's
        `define_macros`, not in the Zig source.
        """
        target_args: list[str] = []
        for arg in cc_args:
            if arg.startswith("--target="):
                target_args = ["-target", arg.removeprefix("--target=")]
        obj_path = Path(obj)
        obj_path.parent.mkdir(parents=True, exist_ok=True)
        header = obj_path.with_name(f"{obj_path.stem}_python.h")
        header.write_text("#include <Python.h>\n")
        bindings = obj_path.with_name(f"{obj_path.stem}_python.zig")
        translate_cmd = [
            *self.zig_base_path,
            "translate-c",
            *target_args,
            "-lc",
            *pp_opts,
            str(header),
        ]
        build_cmd = [
            *self.zig_base_path,
            "build-obj",
            *target_args,
            "-lc",
            "-fPIC",
            "-O",
            "ReleaseSafe",
            "--dep",
            self.PYTHON_MODULE_NAME,
            f"-Mroot={src}",
            f"-M{self.PYTHON_MODULE_NAME}={bindings}",
            f"-femit-bin={obj}",
        ]
        try:
            with bindings.open("w") as out:
                _logger.info("Running zig translate-c: \n%s", " ".join(translate_cmd))
                subprocess.run(translate_cmd, stdout=out, check=True)
            _logger.info("Running zig build-obj: \n%s", " ".join(build_cmd))
            subprocess.run(build_cmd, check=True)
        except (subprocess.CalledProcessError, OSError) as exc:
            raise CompileError(exc) from exc


def zig_build_lib(
    name: str,
    object_files: list[str],
    crosscompile: SupportedPlatforms | None = None,
) -> str:
    """
    Builds a shared library using Zig's native interface (build-lib)
    instead of zig cc.

    Parameters
    ----------
    name: str
        The name of the library to build, without extension.

    object_files: list[str]
        List of object files to include in the shared library.

    crosscompile: SupportedPlatforms | None
        The target platform for cross-compilation.
        If None, builds for the current platform.

    Returns
    -------
    str
        The path to the built shared library.
    """
    cmd = ["python", "-m", "ziglang", "build-lib"]
    if crosscompile is not None:
        cmd.extend(["-target", crosscompile.get_triple_name()])
    # we need position independant code
    cmd.append("-dynamic")
    # as we'll wrapp this into a shared library later
    cmd.append("-fPIC")
    # Python itself is only linked at runtime,
    # so we need to allow undefined symbols
    cmd.append("-fallow-shlib-undefined")
    cmd.extend(["--name", name])
    cmd.extend(object_files)

    _logger.info("Running zig build-lib: \n%s", " ".join(cmd))
    subprocess.run(cmd)
    # Note: zig build-lib produces a file named per _zig_shared_lib_name(name)

    if crosscompile is not None:
        suffix = get_extension_suffix(crosscompile.get_triple_name())
    else:
        suffix = sysconfig.get_config_var("EXT_SUFFIX")
    # copying
    dest_name = f"{name}{suffix}"
    # copying the shared library to the expected name
    shutil.copy(_zig_shared_lib_name(name), dest_name)
    return dest_name


def zig_build_exe(
    name: str,
    object_files: list[str],
    crosscompile: SupportedPlatforms | None = None,
) -> str:
    """
    Builds a shared library using Zig's native interface (build-lib)
    instead of zig cc.

    Parameters
    ----------
    name: str
        The name of the library to build, without extension.

    object_files: list[str]
        List of object files to include in the shared library.

    crosscompile: SupportedPlatforms | None
        The target platform for cross-compilation.
        If None, builds for the current platform.

    Returns
    -------
    str
        The path to the built shared library.
    """
    cmd = ["python", "-m", "ziglang", "build-exe"]
    if crosscompile is not None:
        cmd.extend(["-target", crosscompile.get_triple_name()])
    # we need position independant code
    # Python itself is only linked at runtime,
    # so we need to allow undefined symbols
    cmd.extend(["--name", name])
    cmd.extend(object_files)

    _logger.info("Running zig build-lib: \n%s", " ".join(cmd))
    subprocess.run(cmd)
    # Note: zig build-lib will produce a file named lib{name}.so

    if crosscompile is not None:
        suffix = get_extension_suffix(crosscompile.get_triple_name())
    else:
        suffix = sysconfig.get_config_var("EXT_SUFFIX")
    # copying
    dest_name = f"{name}{suffix}"
    # copying the shared library to the expected name
    # shutil.copy(f"lib{name}.so", dest_name)
    return dest_name


def compile_zig_module(
    name: str,
    folder: PathExists,
    import_path: ImportPath,
    path_solver: PathSolver | None = None,
    flags: list[str] | None = None,
    crosscompile: SupportedPlatforms | None = None,
) -> PathExists:
    path_solver = path_solver or PathSolver()
    flags = list(flags or [])
    if crosscompile is not None:
        # `-Dtarget` is the flag `b.standardTargetOptions(.{})` reads -- the
        # idiomatic way a `build.zig` exposes cross-compilation. Smelt does not
        # control the project's own `build.zig` here (see `run_backend`'s own doc,
        # "a project's own build.zig ... drives zig build end-to-end"), so it is on
        # that build.zig to forward the target to every step that needs it,
        # including locating Python headers for the target.
        flags.append(f"-Dtarget={crosscompile.get_triple_name()}")
    with contextlib.chdir(folder):
        call_command(*ZigCompiler.zig_base_path, "build", *flags)
        lib_path = Path.cwd() / "zig-out" / "lib" / _zig_shared_lib_name(name)
    if not path_exists(lib_path):
        raise SmeltError(
            f"Ran `zig build` successfully, but no library `{lib_path}` was found afterwards"
            "Check that the name of the project is properly configured, as well as your build.zig"
        )
    suffix = (
        get_extension_suffix(crosscompile.get_triple_name())
        if crosscompile is not None
        else sysconfig.get_config_var("EXT_SUFFIX")
    )
    target_path = path_solver.resolve_import_path(
        import_path, file_extension=suffix, should_exist=False
    )
    shutil.move(
        lib_path,
        target_path,
    )
    assert path_exists(target_path)
    return target_path


def compile_zig_executable(
    exe_name: str,
    folder: PathExists,
    flags: list[str] | None = None,
) -> PathExists:
    """
    Runs `zig build` in `folder` and returns the executable `exe_name` that the
    project's `build.zig` installed in `zig-out/bin`. Host builds only.
    """
    with contextlib.chdir(folder):
        call_command(*ZigCompiler.zig_base_path, "build", *(flags or []))
        file_name = f"{exe_name}.exe" if platform.system() == "Windows" else exe_name
        exe_path = Path.cwd() / "zig-out" / "bin" / file_name
    if not path_exists(exe_path):
        raise SmeltError(
            f"Ran `zig build` successfully, but no executable `{exe_path}` was found "
            "afterwards. Check the `exe` name of the project and that your build.zig "
            "installs the executable (`b.installArtifact`)."
        )
    return exe_path


def python_import_library_link_args() -> tuple[list[str], list[str]]:
    """
    Extra `library_dirs`/`libraries` needed to resolve the Python C-API at link time.

    Unlike ELF/Mach-O shared libs, Windows DLLs must resolve __declspec(dllimport)
    symbols (e.g. PyModule_Create2) at link time: link explicitly against the
    Python import library. On POSIX those symbols are resolved at runtime against
    the running interpreter, so nothing extra is needed there.
    """
    if platform.system() != "Windows":
        return [], []
    return (
        [os.path.join(sys.base_prefix, "libs")],
        [f"python{sys.version_info.major}{sys.version_info.minor}"],
    )


def python_embed_library_link_args() -> tuple[list[str], list[str]]:
    """
    Extra `library_dirs`/`libraries` needed to link libpython into an executable that
    embeds the interpreter.

    Unlike an extension module -- loaded *by* an already-running interpreter, which
    resolves the Python C-API against it (see `python_import_library_link_args`) -- an
    embedding executable is the one starting the interpreter, so it must link against
    libpython explicitly on every platform, not just Windows.
    """
    if platform.system() == "Windows":
        return python_import_library_link_args()
    libdir = sysconfig.get_config_var("LIBDIR")
    ldversion = sysconfig.get_config_var("LDVERSION") or sysconfig.get_config_var("VERSION")
    assert ldversion is not None, "sysconfig did not report a Python version to link against"
    return ([libdir] if libdir is not None else []), [f"python{ldversion}"]


def _compile_extension_sources(
    compiler: Compiler,
    extension_obj: Extension,
    include_dirs: list[str],
    crosscompile: SupportedPlatforms | None,
    build_folder: str,
    *,
    py_headers: TargetPythonHeaders | None = None,
) -> tuple[list[str], list[str]]:
    """
    Compiles `extension_obj`'s sources into `build_folder`, returning the produced
    object files alongside the `extra_preargs` (the crosscompile `--target`, if any)
    the caller must also pass to its own link step.

    Shared by `compile_extension` and `compile_executable`: both compile the same way
    and only differ in how the resulting objects are linked.

    `py_headers`, when given for a cross-compile, *replaces* `include_dirs` (the
    caller's host-native `sysconfig` dirs) with `[py_headers.include_dir,
    py_headers.pyconfig_dir]` instead of adding to them: `Python.h`'s own
    `#include "pyconfig.h"` is a quoted include, resolved against the *including
    file's own directory first*, before any `-I` search path at all -- the host's
    `Python.h` has its own, host-native `pyconfig.h` sitting right next to it, so
    as long as *that* `Python.h` is the one actually compiled against, no `-I`
    entry can ever override its sibling file (see `smelt.own_python.TargetPythonHeaders`
    for the full reasoning, and `smelt.vendoring._compile.compile_extension_for_target`
    for the first place this was worked out). Without `py_headers`, cross-compiling
    falls back to the old, still-broken `PYCONFIG_PATH` shim -- kept only so a
    caller that never resolves real target headers does not regress further.
    """
    extra_preargs: list[str] = []
    if crosscompile is not None:
        warnings.warn(
            "Support for cross-compiling is experimental.\n"
            "Do not assume stability from the built artifacts"
        )
        extra_preargs.append(f"--target={crosscompile.get_triple_name()}")
        # Unlike a host-native build (where the toolchain's own default already
        # produces relocatable code), Zig's cross-compile codegen for some targets
        # (observed on aarch64) defaults to non-PIC, absolute-addressed object code
        # -- fine for a `.o` on its own, but refused at link time once it is linked
        # into a `.so` ("relocation R_AARCH64_ABS64 cannot be used against symbol
        # ...; recompile with -fPIC"). Forced explicitly here rather than relying on
        # the target's own default.
        extra_preargs.append("-fPIC")
        if py_headers is not None:
            include_dirs = [str(py_headers.include_dir), str(py_headers.pyconfig_dir)]
        else:
            # TODO: generate/obtain pyconfig.h for the target platform -- this
            # branch is known broken:
            # `PYCONFIG_PATH` never itself holds a `pyconfig.h`, and even if it
            # did, the host's own `Python.h` (still first in `include_dirs`)
            # would still resolve its own, wrong, same-directory `pyconfig.h`
            # first regardless of `-I` order.
            include_dirs = [*include_dirs, PYCONFIG_PATH]

    objects = compiler.compile(
        sources=extension_obj.sources,
        output_dir=build_folder,
        include_dirs=include_dirs + extension_obj.include_dirs,
        extra_preargs=extra_preargs,
        extra_postargs=sanity_msvc_flags(extension_obj.extra_compile_args or []),
        macros=extension_obj.define_macros,
    )
    return objects, extra_preargs


def link_extension_objects(
    objects: Iterable[PathLike[str] | str],
    ext_name: str,
    *,
    compiler: Compiler | None = None,
    libraries: Iterable[str] = (),
    library_dirs: Iterable[str] = (),
    runtime_library_dirs: Iterable[str] = (),
    dest_folder: PathLike[str] | None = None,
    extra_preargs: Iterable[str] = (),
) -> PathExists:
    """
    Links already-compiled object files (as produced by `compile_extension_objects`)
    into a shared library named `ext_name` (already carrying its final suffix).

    The tail end `compile_extension` used to inline before its object-file stage
    became independently observable (`compile_extension_objects`); the two together
    reconstitute `compile_extension`'s own behavior.
    """
    compiler = compiler or ZigCompiler()
    output_dir = dest_folder or "."
    compiler.link_shared_object(
        [str(obj) for obj in objects],
        ext_name,
        output_dir=str(output_dir),
        libraries=list(libraries),
        library_dirs=list(library_dirs),
        runtime_library_dirs=list(runtime_library_dirs),
        extra_preargs=list(extra_preargs),
    )
    return assert_path_exists(os.path.join(output_dir, ext_name))


def compile_extension(
    extension: Path | str | Extension,
    compiler: Compiler | None = None,
    dest_folder: PathLike[str] | None = None,
    crosscompile: SupportedPlatforms | None = None,
    use_zig_native_interface: bool = False,
    *,
    py_headers: TargetPythonHeaders | None = None,
) -> PathExists:
    """
    Standalone function compiling a low-level extension (C, C++ or Zig)
    into a shared library.

    Parameters
    ----------
    extension_path: Path | str | Extension
        Path to the source file to compile,
        or a pre-built Extension object

    compiler: Compiler | None
        The compiler to use,
        spawns a ZigCompiler if omitted

    dest_folder: PathLike[str]
        The folder in which to place the built shared library.
        Defaults to cwd.

    py_headers: TargetPythonHeaders | None
        For `crosscompile`, the target-correct `Python.h`/`pyconfig.h` pair (see
        `smelt.own_python.target_python_headers_for`) -- see
        `_compile_extension_sources`'s own doc for why this matters. Unused for a
        native build.
    """
    compiler = compiler or ZigCompiler()
    libdir = sysconfig.get_config_var("LIBDIR")
    library_dirs = [libdir] if libdir is not None else []
    libraries: list[str] = []

    win_library_dirs, win_libraries = python_import_library_link_args()
    library_dirs += win_library_dirs
    libraries += win_libraries

    if isinstance(extension, (str, Path)):
        if not os.path.exists(extension):
            raise FileNotFoundError(f"Extension does not exists: {extension}")

        # building an extension object for a single source file
        extension = Path(extension)

        if extension.suffix not in compiler.src_extensions:
            raise ValueError(
                f"Unsupported extension: {extension.suffix} "
                f"Supported values: {','.join(compiler.src_extensions)}"
            )
        extension_obj = Extension(
            name=extension.name.replace(extension.suffix, ""),
            sources=[
                str(extension),
            ],
        )
    else:
        extension_obj = extension

    # Compile the C file
    if crosscompile is not None:
        so_suffix = get_extension_suffix(crosscompile.get_triple_name())
        extra_preargs = [f"--target={crosscompile.get_triple_name()}"]
    else:
        so_suffix = sysconfig.get_config_var("EXT_SUFFIX")
        extra_preargs = []

    with tempfile.TemporaryDirectory() as build_folder:
        # TODO: investigate the pure setuptools alternative
        # as the distutils compiler is deprecated
        objects = compile_extension_objects(
            extension_obj, build_folder, compiler, crosscompile, py_headers=py_headers
        )

        # Link it into a shared object
        ext_name = extension_obj.name + so_suffix

        output_dir = dest_folder or "."

        if not use_zig_native_interface:
            link_extension_objects(
                objects,
                ext_name,
                compiler=compiler,
                libraries=extension_obj.libraries + libraries,
                library_dirs=extension_obj.library_dirs + library_dirs,
                runtime_library_dirs=extension_obj.runtime_library_dirs,
                dest_folder=output_dir,
                extra_preargs=extra_preargs,
            )
        else:
            zig_build_lib(extension.name, [str(obj) for obj in objects], crosscompile=crosscompile)
    so_path = os.path.join(output_dir, ext_name)
    return assert_path_exists(so_path)


def compile_extension_objects(
    extension: Path | str | Extension,
    dest_folder: PathLike[str],
    compiler: Compiler | None = None,
    crosscompile: SupportedPlatforms | None = None,
    *,
    py_headers: TargetPythonHeaders | None = None,
) -> list[PathExists]:
    """
    Compiles `extension` the same way `compile_extension` does, but stops short of the
    final link step and returns the relocatable object files instead of a shared
    library.

    For a backend whose module is known at `smelt` build time (as opposed to a
    third-party wheel's prebuilt `.so`), these object files are what lets it skip the
    `.so` + `dlopen()` + RPATH dance entirely: handed to
    `smelt.static_python.build_static_interpreter`, they get linked straight into a
    mode `own` distribution's interpreter and registered with `PyImport_AppendInittab`
    instead.

    Unlike `compile_extension`, `dest_folder` is required and not cleaned up here: the
    objects have to outlive this call to be of any use to that later build step, so
    there is no tempdir to hide the persistence decision behind.

    `py_headers`, for `crosscompile`, is the target-correct `Python.h`/`pyconfig.h`
    pair (see `smelt.own_python.target_python_headers_for`) -- see
    `_compile_extension_sources`'s own doc for why this matters. Unused for a native
    build.
    """
    compiler = compiler or ZigCompiler()
    include_dirs = [sysconfig.get_path("include"), sysconfig.get_path("platinclude")]

    if isinstance(extension, (str, Path)):
        if not os.path.exists(extension):
            raise FileNotFoundError(f"Extension does not exists: {extension}")

        extension = Path(extension)
        if extension.suffix not in compiler.src_extensions:
            raise ValueError(
                f"Unsupported extension: {extension.suffix} "
                f"Supported values: {','.join(compiler.src_extensions)}"
            )
        extension_obj = Extension(
            name=extension.name.replace(extension.suffix, ""),
            sources=[str(extension)],
        )
    else:
        extension_obj = extension

    objects, _extra_preargs = _compile_extension_sources(
        compiler, extension_obj, include_dirs, crosscompile, str(dest_folder), py_headers=py_headers
    )
    return [assert_path_exists(obj) for obj in objects]


def compile_executable(
    extension: Path | str | Extension,
    compiler: Compiler | None = None,
    dest_folder: PathLike[str] | None = None,
    crosscompile: SupportedPlatforms | None = None,
    *,
    py_headers: TargetPythonHeaders | None = None,
) -> PathExists:
    """
    Standalone function compiling a low-level source (C, C++ or Zig) into a native,
    Python-embedding executable -- the executable counterpart of `compile_extension`.

    Parameters
    ----------
    extension: Path | str | Extension
        Path to the source file to compile,
        or a pre-built Extension object

    compiler: Compiler | None
        The compiler to use,
        spawns a ZigCompiler if omitted

    dest_folder: PathLike[str]
        The folder in which to place the built executable.
        Defaults to cwd.

    py_headers: TargetPythonHeaders | None
        For `crosscompile`, the target-correct `Python.h`/`pyconfig.h` pair (see
        `smelt.own_python.target_python_headers_for`) -- see
        `_compile_extension_sources`'s own doc for why this matters. Unused for a
        native build.
    """
    compiler = compiler or ZigCompiler()
    include_dirs = [sysconfig.get_path("include"), sysconfig.get_path("platinclude")]
    embed_library_dirs, embed_libraries = python_embed_library_link_args()

    if isinstance(extension, (str, Path)):
        if not os.path.exists(extension):
            raise FileNotFoundError(f"Extension does not exists: {extension}")

        extension = Path(extension)
        if extension.suffix not in compiler.src_extensions:
            raise ValueError(
                f"Unsupported extension: {extension.suffix} "
                f"Supported values: {','.join(compiler.src_extensions)}"
            )
        extension_obj = Extension(
            name=extension.name.replace(extension.suffix, ""),
            sources=[
                str(extension),
            ],
        )
    else:
        extension_obj = extension

    exe_suffix = sysconfig.get_config_var("EXE") or (
        ".exe" if platform.system() == "Windows" else ""
    )

    with tempfile.TemporaryDirectory() as build_folder:
        objects, extra_preargs = _compile_extension_sources(
            compiler, extension_obj, include_dirs, crosscompile, build_folder, py_headers=py_headers
        )

        exe_name = extension_obj.name + exe_suffix
        output_dir = dest_folder or "."

        compiler.link_executable(
            objects,
            exe_name,
            output_dir=str(output_dir),
            libraries=extension_obj.libraries + embed_libraries,
            library_dirs=extension_obj.library_dirs + embed_library_dirs,
            runtime_library_dirs=extension_obj.runtime_library_dirs,
            extra_preargs=extra_preargs,
        )
    exe_path = os.path.join(output_dir, exe_name)
    return assert_path_exists(exe_path)
