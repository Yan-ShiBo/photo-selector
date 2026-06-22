"""photo-selector · Windows 启动器（Python 部分）

由 启动_Windows.bat 调用。

职责：
1. 准备 .venv
2. 安装选片模式依赖
3. 使用 GPU 启动 app.py

约定：
- 项目根目录 = 本脚本所在目录的父目录
- venv 位于项目根目录的 .venv/
- 依赖安装记录在 .pic_selecter_install.json
"""

from __future__ import annotations

import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
if sys.stdout.encoding.lower() != "utf-8" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except:
        pass
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
INSTALL_INFO = ROOT / ".pic_selecter_install.json"

IS_WIN = os.name == "nt"
PY_IN_VENV = VENV / ("Scripts" if IS_WIN else "bin") / ("python.exe" if IS_WIN else "python")

# 国内镜像源（pip / HuggingFace）。设 PHOTO_SELECTOR_NO_MIRROR=1 关闭。
USE_MIRROR = os.environ.get("PHOTO_SELECTOR_NO_MIRROR", os.environ.get("PIANKE_NO_MIRROR", "0")) != "1"
PYPI_MIRROR = "https://pypi.tuna.tsinghua.edu.cn/simple/"
PYPI_MIRROR_HOST = "pypi.tuna.tsinghua.edu.cn（清华大学）"
HF_MIRROR = "https://hf-mirror.com"  # HuggingFace 镜像（DINOv2、NIMA 等模型）
PYTORCH_CUDA_FLAVOR = os.environ.get("PHOTO_SELECTOR_TORCH_CUDA", os.environ.get("PIANKE_TORCH_CUDA", "cu128"))
PYTORCH_CUDA_INDEX = os.environ.get(
    "PHOTO_SELECTOR_TORCH_INDEX_URL",
    os.environ.get(
        "PIANKE_TORCH_INDEX_URL",
        f"https://download.pytorch.org/whl/{PYTORCH_CUDA_FLAVOR}",
    ),
)

APP_MODES = ["expert"]
APP_RUNTIME = "gpu"
APP_EXTRAS = ["expert", "dev"]


MODE_LABELS = {
    "expert": "photo-selector 选片模式（基础工具 + qwen3-vl:8b + qwen3:14b）",
}


# ---------- 输出 ----------

def banner(text: str) -> None:
    print()
    print("━" * 56)
    print(f"  {text}")
    print("━" * 56)


def step(idx: int, total: int, text: str) -> None:
    print(f"\n[{idx}/{total}] {text}")


def info(text: str) -> None:
    print(f"  • {text}")


def warn(text: str) -> None:
    print(f"  ⚠ {text}")


def die(text: str) -> None:
    print(f"\n❌ {text}", file=sys.stderr)
    print("\n按回车键退出...", file=sys.stderr)
    try:
        input()
    except EOFError:
        pass
    sys.exit(1)


# ---------- 安装信息持久化 ----------

def load_install() -> dict:
    if INSTALL_INFO.exists():
        try:
            return json.loads(INSTALL_INFO.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_install(data: dict) -> None:
    INSTALL_INFO.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------- 模式选择 ----------

def ask_modes(previous: list[str] | None) -> list[str]:
    info("启动选片工作流：选片模式")
    return APP_MODES[:]


def ask_runtime(previous: str | None) -> str:
    info("运行设备固定为 GPU")
    return APP_RUNTIME


def ensure_venv() -> None:
    if PY_IN_VENV.exists():
        _enable_system_site_packages()
        return
    info("创建虚拟环境 .venv/（首次约 5-30 秒）...")
    subprocess.check_call([sys.executable, "-m", "venv", "--system-site-packages", str(VENV)])
    _enable_system_site_packages()
    info("虚拟环境已就绪")


def _enable_system_site_packages() -> None:
    cfg = VENV / "pyvenv.cfg"
    if not cfg.exists():
        return
    text = cfg.read_text(encoding="utf-8", errors="ignore")
    if "include-system-site-packages = true" in text.lower():
        return
    lines = []
    seen = False
    for line in text.splitlines():
        if line.lower().startswith("include-system-site-packages"):
            lines.append("include-system-site-packages = true")
            seen = True
        else:
            lines.append(line)
    if not seen:
        lines.append("include-system-site-packages = true")
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    info("已启用 .venv 继承系统 GPU Python 包")


# 选片模式的预估安装时间（用于打印让用户心里有数）
MODE_TIME_ESTIMATE = {
    "expert": "5-20 分钟（取决于网速；torch/insightface/pyiqa 加起来较大）",
}


def pip_install(
    packages: list[str],
    *,
    index_url: str | None = None,
    extra_index_urls: list[str] | None = None,
    upgrade: bool = False,
    force_reinstall: bool = False,
) -> None:
    if not packages:
        return
    extra_index_urls = list(extra_index_urls or [])
    cmd = [str(PY_IN_VENV), "-m", "pip", "install",
           "--disable-pip-version-check", "--no-input"]
    if upgrade:
        cmd.append("--upgrade")
    if force_reinstall:
        cmd.append("--force-reinstall")
    if index_url:
        cmd += ["-i", index_url]
        for url in extra_index_urls:
            cmd += ["--extra-index-url", url]
    elif USE_MIRROR:
        cmd += ["-i", PYPI_MIRROR,
                "--extra-index-url", "https://pypi.org/simple/"]
    cmd += packages
    if index_url:
        info(f"使用指定安装源：{index_url}")
    elif USE_MIRROR:
        info(f"使用国内镜像源：{PYPI_MIRROR_HOST}")
        info("（海外用户想用 PyPI 官方源请在终端先 `export PIANKE_NO_MIRROR=1` 再启动）")
    info("接下来会看到 pip 滚动下载进度条——只要在动就是在装，不要关窗口。")
    print()
    subprocess.check_call(cmd)
    print()
    _ensure_opencv_single()


def _ensure_opencv_single() -> None:
    """OpenCV 三个发行包（opencv-python / opencv-python-headless / opencv-contrib-python）
    共存会导致 cv2 主包覆盖 contrib 的子模块（saliency 等失效）。

    insightface / pyiqa 等传递依赖经常偷偷拉进来 opencv-python——
    每次 install 之后强制做一次清理，再 force-reinstall contrib 版恢复 cv2 文件。
    """
    py = str(PY_IN_VENV)
    # 检查是否有冲突包
    rc = subprocess.run(
        [py, "-c",
         "import importlib.metadata as m; "
         "names={'opencv-python', 'opencv-python-headless'}; "
         "found=[n for n in names if any(d.metadata['Name'].lower()==n for d in m.distributions())]; "
         "print('|'.join(found))"],
        capture_output=True, text=True,
    )
    conflicts = [s for s in (rc.stdout or "").strip().split("|") if s]
    if not conflicts:
        return
    info(f"检测到冲突的 OpenCV 包：{', '.join(conflicts)}，正在清理...")
    subprocess.call([py, "-m", "pip", "uninstall", "-y", *conflicts])
    # 重新拉 contrib 修复 cv2 共享文件
    cmd = [py, "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "--force-reinstall", "--no-deps"]
    if USE_MIRROR:
        cmd += ["-i", PYPI_MIRROR, "--extra-index-url", "https://pypi.org/simple/"]
    cmd += ["opencv-contrib-python>=4.9"]
    subprocess.check_call(cmd)
    info("OpenCV 已修复（只保留 contrib 版） ✓")


def packages_for_modes(modes: list[str]) -> list[str]:
    extras = ",".join(APP_EXTRAS)
    return ["-e", f".[{extras}]"]


def wants_cuda_backend(modes: list[str], runtime: str = "auto") -> bool:
    if not any(m in {"expert"} for m in modes):
        return False
    if os.environ.get("PHOTO_SELECTOR_FORCE_CPU", os.environ.get("PIANKE_FORCE_CPU", "0")) == "1":
        return False
    return shutil.which("nvidia-smi") is not None


def pip_uninstall(packages: list[str]) -> None:
    if not packages:
        return
    subprocess.call([str(PY_IN_VENV), "-m", "pip", "uninstall", "-y", *packages])


def _has_cuda_torch() -> bool:
    code = (
        "import torch; "
        "raise SystemExit(0 if torch.cuda.is_available() else 1)"
    )
    return subprocess.call([str(PY_IN_VENV), "-c", code]) == 0


def _cuda_torch_backend_sig() -> str:
    if _has_cuda_torch():
        return "cuda:system"
    return f"cuda:{PYTORCH_CUDA_FLAVOR}"


def _has_onnx_gpu() -> bool:
    code = (
        "import onnxruntime as ort; "
        "providers=ort.get_available_providers(); "
        "raise SystemExit(0 if 'CUDAExecutionProvider' in providers else 1)"
    )
    return subprocess.call([str(PY_IN_VENV), "-c", code]) == 0


def ensure_runtime_backends(modes: list[str], runtime: str = "auto") -> str:
    if not any(m in {"expert"} for m in modes):
        return "none"
    if wants_cuda_backend(modes, runtime):
        info("检测到 NVIDIA GPU，准备 GPU 推理后端")
        if _has_cuda_torch():
            info("已发现可用 CUDA PyTorch，跳过 torch 重装")
            torch_backend = "cuda:system"
        else:
            info(f"安装 CUDA 版 PyTorch（{PYTORCH_CUDA_FLAVOR}）")
            pip_install(
                ["torch>=2.2", "torchvision>=0.17"],
                index_url=PYTORCH_CUDA_INDEX,
                upgrade=True,
                force_reinstall=True,
            )
            torch_backend = f"cuda:{PYTORCH_CUDA_FLAVOR}"
        if _has_onnx_gpu():
            info("已发现 ONNX Runtime CUDAExecutionProvider，跳过 onnxruntime-gpu 重装")
        else:
            pip_install(
                ["onnxruntime-gpu>=1.16"],
                index_url=PYPI_MIRROR if USE_MIRROR else "https://pypi.org/simple/",
                extra_index_urls=["https://pypi.org/simple/"] if USE_MIRROR else [],
                upgrade=True,
                force_reinstall=False,
            )
        return torch_backend
    raise RuntimeError("未检测到 NVIDIA GPU；photo-selector 当前启动脚本固定要求 GPU。")


def ensure_dependencies(modes: list[str], install: dict, force: bool) -> None:
    """按模式列表安装依赖。已装过且模式/runtime 未变则跳过。"""
    runtime = (install.get("runtime") or "auto").strip().lower()
    packages = packages_for_modes(modes)
    backend_sig = "none"
    if any(m in {"expert"} for m in modes):
        backend_sig = f"vision:{_cuda_torch_backend_sig() if wants_cuda_backend(modes, runtime) else 'cpu'}"
    sig = "|".join(sorted(packages + [backend_sig]))
    last_sig = install.get("packages_sig")
    if not force and last_sig == sig and PY_IN_VENV.exists():
        info("依赖已是最新，跳过安装")
        return

    friendly_names = {"expert": "选片模式"}
    est = "、".join(f"{friendly_names.get(m, m)}（{MODE_TIME_ESTIMATE[m]}）" for m in modes)
    info(f"准备安装 {len(packages)} 个 pip 包，预计耗时：{est}")
    runtime_backend = ensure_runtime_backends(modes, runtime)
    pip_install(packages)
    install["packages_sig"] = sig
    install["modes"] = modes
    install["runtime_backend"] = runtime_backend
    save_install(install)
    info("依赖安装完成 ✓")



# ---------- 启动 app ----------

def run_app(port: int) -> int:
    env = os.environ.copy()
    if USE_MIRROR:
        # 让 transformers / huggingface_hub 走国内镜像
        env.setdefault("HF_ENDPOINT", HF_MIRROR)
    runtime = APP_RUNTIME
    env["PIC_SELECTER_RUNTIME"] = runtime
    cmd = [str(PY_IN_VENV), "app.py", "--port", str(port), "--runtime", runtime]
    try:
        return subprocess.call(cmd, cwd=str(ROOT), env=env)
    except KeyboardInterrupt:
        return 0


# ---------- 主流程 ----------

def main() -> int:
    print()
    print("=" * 56)
    print("  photo-selector launcher")
    print("  服务启动后浏览器会自动打开。")
    print("  ⚠ 关闭本窗口 = 停止服务。挑完片再关。")
    print("=" * 56)
    print()

    if not (ROOT / "app.py").exists():
        die(f"未找到 app.py（期望路径：{ROOT / 'app.py'}）。请确认启动器放在项目根目录。")

    install = load_install()
    modes = ask_modes(install.get("modes") or [])
    install["modes"] = modes
    runtime = ask_runtime(install.get("runtime"))
    install["runtime"] = runtime
    save_install(install)

    ensure_venv()
    ensure_dependencies(modes, install, force=False)

    port = int(os.environ.get("PIC_SELECTER_PORT", "5057"))
    rc = run_app(port)

    if rc != 0:
        warn(f"app.py 以非零状态退出（{rc}）")
        try:
            input("按回车键退出...")
        except EOFError:
            pass
    return rc


if __name__ == "__main__":
    sys.exit(main())

