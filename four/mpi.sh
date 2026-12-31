#!/usr/bin/env bash
# Ubuntu 24.04 amd64 on fancych has the runtime dependencies but no launcher or MPI modules.
# Invoke from the repo root inside a 17-core allocation with the project venv active.
set -euo pipefail
umask 077
dest=${1:?usage: bash four/mpi.sh /absolute/path/to/a/fresh/prefix}
[[ $dest == /* && ! -e "$dest" && -f tools/build_qualikiz.py ]] || {
  echo 'Choose a fresh absolute path outside the checkout and run from the repo root.' >&2
  exit 1
}
[[ $(uname -m) == x86_64 ]]
mkdir -p "$dest"
(
  cd "$dest"
  cat >pkgs.sha256 <<'HASHES'
b99dc4516afc262ad59b52128784565bda9ef16bbe8de4500699d87ec67b1f34  openmpi-bin_4.1.6-7ubuntu2_amd64.deb
1246554675cd86baa4e7e2e4195bed0f7a16d6538d484c347e2379f82791f821  openmpi-common_4.1.6-7ubuntu2_all.deb
4709aa89fd1064c6df3b8e7e460f530d8f2df24937a1d8df8fbf4948b391e99b  libopenmpi3t64_4.1.6-7ubuntu2_amd64.deb
0468721220ae0ec0969f12c41092a4dc370dbf2d14cbdb8b02aa43888f845acc  libopenmpi-dev_4.1.6-7ubuntu2_amd64.deb
HASHES
  while read -r _ pkg; do
    curl --fail --location --silent --show-error --retry 2 --connect-timeout 20 \
      "https://mirrors.tuna.tsinghua.edu.cn/ubuntu/pool/universe/o/openmpi/$pkg" -o "$pkg"
  done < pkgs.sha256
  sha256sum -c pkgs.sha256
  while read -r _ pkg; do
    dpkg-deb -x "$pkg" mpi
  done < pkgs.sha256
  ln -s orterun mpi/usr/bin/mpirun
  cat >mpifort <<'FORT'
#!/usr/bin/env bash
lib="$OPAL_PREFIX/lib/x86_64-linux-gnu"
exec gfortran -I"$lib/fortran/gfortran-mod-15/openmpi" "$@" -L"$lib" -l:libmpi_mpifh.so.40 -l:libmpi.so.40
FORT
  chmod 700 mpifort
  cat >mpi.sh <<'MENV'
_ql_mpi="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OPAL_PREFIX="$_ql_mpi/mpi/usr"
export PATH="$OPAL_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$OPAL_PREFIX/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMPI_MCA_plm=isolated OMPI_MCA_ras=^slurm OMPI_MCA_ess=^slurm OMPI_MCA_btl=self,vader,tcp OMPI_MCA_pml=ob1
export JAX_PLATFORMS=cpu
export MPIFC="$_ql_mpi/mpifort" OMPI_MCA_rmaps_base_oversubscribe=1
unset _ql_mpi
MENV
)
. "$dest/mpi.sh"
mpirun --version
python -u tools/build_qualikiz.py --output "$dest/build" --native
python -u tools/check_qualikiz.py --cores 17 --build "$dest/build"
