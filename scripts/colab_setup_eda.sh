#!/usr/bin/env bash
# Bulletproof installer for Open-Source EDA tools + Open PDK Liberty files on Google Colab (Ubuntu 22.04/24.04 x86_64)
# Installs:
#   1. YosysHQ OSS CAD Suite (yosys, yosys-abc, eqy, verilator, iverilog)
#   2. OpenROAD (includes embedded OpenSTA for timing, area, and power signoff proxies)
#   3. NanGate45 (45nm) and ASAP7 (predictive 7nm) standard-cell Liberty (.lib) files from OpenROAD-flow-scripts
#
# Usage in Colab:
#   !bash scripts/colab_setup_eda.sh /content/eda_tools
set -euo pipefail

INSTALL_ROOT="${1:-/content/eda_tools}"
mkdir -p "${INSTALL_ROOT}/pdk/nangate45" "${INSTALL_ROOT}/pdk/asap7"

echo "=== [1/4] Installing base Ubuntu runtime dependencies ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq curl jq wget ca-certificates tar gzip bzip2 \
    libx11-6 libfontconfig1 libxkbcommon0 libgomp1 libtcl8.6 tcl-tclreadline >/dev/null

echo "=== [2/4] Installing YosysHQ OSS CAD Suite (Yosys, ABC, EQY, Verilator) ==="
if [ ! -x "${INSTALL_ROOT}/oss-cad-suite/bin/yosys" ]; then
    OSS_URL=$(curl -fsSL https://api.github.com/repos/YosysHQ/oss-cad-suite-build/releases/latest \
        | jq -r '.assets[] | select(.name | test("oss-cad-suite-linux-x64-.*\\.tgz$")) | .browser_download_url' \
        | head -n 1)
    if [ -n "${OSS_URL}" ] && [ "${OSS_URL}" != "null" ]; then
        echo "Downloading OSS CAD Suite from ${OSS_URL} ..."
        curl -fL --retry 3 "${OSS_URL}" -o /tmp/oss-cad-suite.tgz
        tar -xzf /tmp/oss-cad-suite.tgz -C "${INSTALL_ROOT}"
        rm -f /tmp/oss-cad-suite.tgz
    else
        echo "WARNING: Could not resolve latest OSS CAD Suite URL; falling back to apt yosys/iverilog/verilator."
        apt-get install -y -qq yosys iverilog verilator
    fi
else
    echo "OSS CAD Suite already present at ${INSTALL_ROOT}/oss-cad-suite"
fi

echo "=== [3/4] Installing OpenROAD (with OpenSTA) ==="
if ! command -v openroad >/dev/null 2>&1 && [ ! -x "${INSTALL_ROOT}/openroad/bin/openroad" ]; then
    UBUNTU_VER=$(lsb_release -rs 2>/dev/null || . /etc/os-release && echo "${VERSION_ID:-24.04}")
    DEB_URL=""
    TAR_URL=""

    # Query /releases (not /releases/latest) so pre-releases & daily Ubuntu 24.04 builds are found
    for REPO in "The-OpenROAD-Project/OpenROAD" "Precision-Innovations/OpenROAD"; do
        OR_JSON=$(curl -fsSL "https://api.github.com/repos/${REPO}/releases?per_page=15" 2>/dev/null || echo "[]")
        DEB_URL=$(echo "${OR_JSON}" | jq -r --arg uv "${UBUNTU_VER}" \
            '[.[] | .assets[]? | select(.name | test("openroad.*" + $uv + ".*\\.deb$"; "i"))] | .[0].browser_download_url // empty')
        if [ -z "${DEB_URL}" ]; then
            DEB_URL=$(echo "${OR_JSON}" | jq -r \
                '[.[] | .assets[]? | select(.name | test("openroad.*(amd64|ubuntu).*\\.deb$"; "i"))] | .[0].browser_download_url // empty')
        fi
        if [ -z "${DEB_URL}" ]; then
            TAR_URL=$(echo "${OR_JSON}" | jq -r \
                '[.[] | .assets[]? | select(.name | test("openroad.*linux.*(x86_64|amd64).*\\.tar\\.(gz|xz)$"; "i"))] | .[0].browser_download_url // empty')
        fi
        if [ -n "${DEB_URL}" ] || [ -n "${TAR_URL}" ]; then
            echo "Found OpenROAD release asset in ${REPO} (Ubuntu ${UBUNTU_VER})"
            break
        fi
    done

    if [ -n "${DEB_URL}" ]; then
        echo "Downloading OpenROAD .deb from ${DEB_URL} ..."
        curl -fL --retry 3 "${DEB_URL}" -o /tmp/openroad.deb
        apt-get install -y -qq /tmp/openroad.deb || apt-get install -f -y -qq
        rm -f /tmp/openroad.deb
    elif [ -n "${TAR_URL}" ]; then
        echo "Downloading OpenROAD tarball from ${TAR_URL} ..."
        curl -fL --retry 3 "${TAR_URL}" -o /tmp/openroad.tar.gz
        mkdir -p "${INSTALL_ROOT}/openroad"
        tar --no-overwrite-dir --strip-components=1 -xaf /tmp/openroad.tar.gz -C "${INSTALL_ROOT}/openroad"
        rm -f /tmp/openroad.tar.gz
    else
        echo "NOTE: Could not auto-fetch OpenROAD release asset. Yosys+ABC static area/delay proxy remains fully functional."
    fi
else
    echo "OpenROAD already installed."
fi

echo "=== [4/4] Fetching Open Standard-Cell Liberty & LEF Libraries (NanGate45 & ASAP7) ==="
ORFS_RAW="https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms"
NG45_LIB="${INSTALL_ROOT}/pdk/nangate45/NangateOpenCellLibrary_typical.lib"
if [ ! -f "${NG45_LIB}" ]; then
    curl -fL --retry 3 \
        "${ORFS_RAW}/nangate45/lib/NangateOpenCellLibrary_typical.lib" \
        -o "${NG45_LIB}"
fi
# Fetch NanGate45 tech + macro LEFs (required by OpenROAD `link_design` for OpenDB + OpenSTA)
NG45_TECH_LEF="${INSTALL_ROOT}/pdk/nangate45/NangateOpenCellLibrary.tech.lef"
NG45_MACRO_LEF="${INSTALL_ROOT}/pdk/nangate45/NangateOpenCellLibrary.macro.lef"
if [ ! -f "${NG45_TECH_LEF}" ]; then
    curl -fL --retry 3 "${ORFS_RAW}/nangate45/lef/NangateOpenCellLibrary.tech.lef" -o "${NG45_TECH_LEF}"
fi
if [ ! -f "${NG45_MACRO_LEF}" ]; then
    curl -fL --retry 3 "${ORFS_RAW}/nangate45/lef/NangateOpenCellLibrary.macro.mod.lef" -o "${NG45_MACRO_LEF}" \
        || curl -fL --retry 3 "${ORFS_RAW}/nangate45/lef/NangateOpenCellLibrary.macro.lef" -o "${NG45_MACRO_LEF}"
fi

# Fetch ASAP7 RVT typical/TT core combinational + sequential liberty slices + LEFs for 7nm experiments
ASAP7_BASE="${ORFS_RAW}/asap7/lib/NLDM"
for f in \
    asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib.gz \
    asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib.gz \
    asap7sc7p5t_AO_RVT_TT_nldm_211120.lib.gz \
    asap7sc7p5t_OA_RVT_TT_nldm_211120.lib.gz \
    asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib; do
    OUT_FILE="${INSTALL_ROOT}/pdk/asap7/${f%.gz}"
    if [ ! -f "${OUT_FILE}" ]; then
        if [[ "${f}" == *.gz ]]; then
            curl -fsSL "${ASAP7_BASE}/${f}" | gunzip > "${OUT_FILE}" || rm -f "${OUT_FILE}"
        else
            curl -fsSL "${ASAP7_BASE}/${f}" -o "${OUT_FILE}" || rm -f "${OUT_FILE}"
        fi
    fi
done

ASAP7_TECH_LEF="${INSTALL_ROOT}/pdk/asap7/asap7_tech_1x_201209.lef"
ASAP7_MACRO_LEF="${INSTALL_ROOT}/pdk/asap7/asap7sc7p5t_28_R_1x_220121a.lef"
if [ ! -f "${ASAP7_TECH_LEF}" ]; then
    curl -fL --retry 3 "${ORFS_RAW}/asap7/lef/asap7_tech_1x_201209.lef" -o "${ASAP7_TECH_LEF}"
fi
if [ ! -f "${ASAP7_MACRO_LEF}" ]; then
    curl -fL --retry 3 "${ORFS_RAW}/asap7/lef/asap7sc7p5t_28_R_1x_220121a.lef" -o "${ASAP7_MACRO_LEF}"
fi

# Fix upstream ASAP7 INVBUF_220122.lib missing trailing semicolons on `area : <val>` lines
# (Yosys/ABC strict Liberty->SCL parser drops all 37 BUF/INV cells without this fix!)
sed -i -E 's/^([[:space:]]*area[[:space:]]*:[[:space:]]*[0-9.eE+-]+)[[:space:]]*$/\1;/' "${INSTALL_ROOT}"/pdk/asap7/*.lib
rm -rf /tmp/yosys-liberty-scl-cache-*

echo ""
echo "=== Setup Complete ==="
echo "Add to PATH in Python/Colab:"
echo "  ${INSTALL_ROOT}/oss-cad-suite/bin:${INSTALL_ROOT}/openroad/bin"
echo "NanGate45 Liberty: ${NG45_LIB}"
export PATH="${INSTALL_ROOT}/oss-cad-suite/bin:${INSTALL_ROOT}/openroad/bin:${PATH}"
command -v yosys && yosys -V || true
command -v openroad && openroad -version || true
command -v verilator && verilator --version || true
