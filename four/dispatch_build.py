"""Build opt-in counted variants without writing to the archived solver tree."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from multistep.files import ROOT, output, read, seal, sha
from multistep.protocol import require

DOC = ROOT / "four/TASK_COVERAGE.zh-CN.md"
VARIANTS = ("trace", "checked")
MODULE = "mod_qualikiz.f90"


def once(text, before, after):
    require(text.count(before) == 1, "Unexpected Fortran statement " + before)
    return text.replace(before, after)


def instrument(source, variant):
    require(variant in VARIANTS, "Unknown diagnostic mode")
    marker = "  SUBROUTINE DistriTask("
    require(source.count(marker) == 1, "Different distribution subroutine")
    start = source.index(marker)
    end = source.index("  END SUBROUTINE DistriTask", start)
    d = source[start:end]
    checked = variant == "checked"
    d = once(
        d,
        "    IMPLICIT NONE",
        "    USE omp_lib, ONLY: omp_get_wtime\n    IMPLICIT NONE",
    )
    top = "    !Initialize for all procs"
    common = """    INTEGER :: tq_enter(NumTasks),tq_count(NumTasks),tq_j
    tq_enter(:)=0
"""
    if not checked:
        common = (
            """    INTEGER :: tq_initial,tq_offer,tq_start,tq_reset,tq_delay
    CHARACTER(LEN=16) :: tq_mode
    DOUBLE PRECISION :: tq_wait
"""
            + common
            + """    tq_offer=0
    tq_start=0
    tq_initial=MERGE(1,0,Complete0)
    tq_reset=0
    tq_delay=0
    CALL GET_ENVIRONMENT_VARIABLE("QLK_TRACE_RESET",tq_mode)
    IF(TRIM(tq_mode)=="1") tq_reset=1
    CALL GET_ENVIRONMENT_VARIABLE("QLK_TRACE_DELAY",tq_mode)
    IF(TRIM(tq_mode)=="1") tq_delay=1
    IF(tq_reset==1) Complete0=.FALSE.
"""
        )
        d = once(
            d,
            "                   NoTask = Task\n                   Complete0 = .FALSE.",
            "                   NoTask = Task\n                   IF(tq_offer==0) tq_offer=Task\n                   Complete0 = .FALSE.",
        )
        d = once(
            d,
            "          complete0=.TRUE.",
            """          IF(tq_delay==1) THEN
             tq_wait=omp_get_wtime()+0.020D0
             DO WHILE(omp_get_wtime()<tq_wait)
                CONTINUE
             ENDDO
          ENDIF
          complete0=.TRUE.""",
        )
    else:
        common += "    Complete0=.FALSE.\n"
    d = once(d, top, common + top)
    statement = "CALL calc(iradcoord, iwavenum)"
    require(d.count(statement) == 3, "Unknown calc call count")
    before = "tq_enter(NoTask)=tq_enter(NoTask)+1\n"
    if not checked:
        before += "                   IF(tq_start==0) tq_start=NoTask\n"
    d = d.replace(statement, before + "                   " + statement)
    code = """
    CALL MPI_ALLREDUCE(tq_enter,tq_count,NumTasks,MPI_INTEGER,MPI_SUM,MPI_COMM_WORLD,ierr)
"""
    if not checked:
        code += """    IF (rank==0) THEN
       WRITE(*,'(A,*(1X,I0))') 'QLK_COVERAGE',NumTasks,tq_initial,tq_offer,tq_start,tq_reset,tq_delay,tq_count
       FLUSH(6)
    ENDIF
"""
    else:
        code += """    DO tq_j=1,NumTasks
       iradcoord=MOD(tq_j-1,dimx)+1
       IF (rho(iradcoord)>=rhomin .AND. rho(iradcoord)<=rhomax) THEN
          IF (tq_count(tq_j)==1) CYCLE
       ELSE
          IF (tq_count(tq_j)==0) CYCLE
       ENDIF
       IF (rank==0) WRITE(*,*) 'Unexpected QuaLiKiz task coverage',tq_j,tq_count(tq_j)
       CALL MPI_ABORT(MPI_COMM_WORLD,72,ierr)
       ERROR STOP 72
    ENDDO
"""
    return source[:start] + d + code + source[end:]


def build(base, dest, variant):
    sys.path.insert(0, str(ROOT / "tools"))
    import build_qualikiz as builder
    from check_qualikiz import engines

    engines(base)
    reference = read(base / "build.json")
    compiler = shutil.which(os.environ.get("MPIFC", "mpifort"))
    require(
        compiler
        and subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
        == reference["compiler"],
        "Use original MPI and compiler",
    )
    src = builder.VENDOR / "src"
    driver = builder.REFERENCE / "src/qlk_repeat.f90"
    flags = reference["flags"]
    require(
        flags
        in (
            builder.FLAGS,
            [*builder.FLAGS, "-march=native", "-flto=1", "-fno-strict-aliasing"],
        ),
        "Use original build flags",
    )
    for file in (src / MODULE, driver):
        require(
            reference["inputs"][file.relative_to(ROOT).as_posix()] == sha(file),
            "Unbound source",
        )
    require(not dest.exists(), "Choose a fresh build path")
    dst = output(dest)
    work = output(dst / "objects")
    patched = work / MODULE
    patched.write_text(instrument((src / MODULE).read_text(), variant))
    obj = base / "objects"
    objs = ["qlk_version.o", *(name + ".o" for name in builder.MODULES)]
    objs.extend(
        f.stem + ".o" for group in builder.support_sources().values() for f in group
    )
    inherited = {name: sha(obj / name) for name in objs if name != "mod_qualikiz.o"}
    cmd = [compiler, *flags, "-I" + str(src), "-I" + str(obj)]
    subprocess.run([*cmd, "-c", str(patched)], cwd=work, check=True)
    objects = [str((work if p == "mod_qualikiz.o" else obj) / p) for p in objs]
    subprocess.run(
        [*cmd, str(driver), *objects, "-o", str(dst / "qlk_repeat")],
        cwd=work,
        check=True,
    )
    seal(
        dst / "coverage.json",
        {
            "variant": variant,
            "source": sha(src / MODULE),
            "copy": sha(patched),
            "base": sha(base / "build.json"),
            "code": sha(Path(__file__)),
            "objects": inherited,
            "driver": sha(driver),
            "binary": sha(dst / "qlk_repeat"),
        },
    )
    print("BUILT", variant, sha(dst / "qlk_repeat"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("variant", choices=VARIANTS)
    a = cli.parse_args()
    build(a.base.resolve(), a.dest.resolve(), a.variant)
