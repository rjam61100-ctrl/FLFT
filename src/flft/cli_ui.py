"""Terminal UI helpers for FLFT CLI: gradient ASCII banner and live status monitor."""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from typing import List, Optional

import torch

try:
    import psutil

    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False

try:
    from rich.console import Console
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table

    _HAS_RICH = True
except ImportError:
    _HAS_RICH = False


LOGO_LINES = r"""
  ███████╗██╗     ███████╗████████╗
  ██╔════╝██║     ██╔════╝╚══██╔══╝
  █████╗  ██║     █████╗     ██║   
  ██╔══╝  ██║     ██╔══╝     ██║   
  ██║     ███████╗██║        ██║   
  ╚═╝     ╚══════╝╚═╝        ╚═╝   
""".strip("\n").splitlines()

# Top-to-bottom blue -> white RGB gradient palette.
GRADIENT_COLORS = [
    (0, 102, 255),
    (0, 140, 255),
    (51, 173, 255),
    (128, 204, 255),
    (204, 232, 255),
    (255, 255, 255),
]


def _enable_windows_ansi() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_ulong()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:
        pass


def print_flft_gradient(subtitle: str = "Frozen-Local Fine-Tuning CLI  v0.4") -> None:
    """Print the blue-to-white RGB gradient FLFT logo."""
    _enable_windows_ansi()
    use_color = sys.stdout.isatty() or os.environ.get("FORCE_COLOR") == "1"
    for line, (r, g, b) in zip(LOGO_LINES, GRADIENT_COLORS):
        if use_color:
            print(f"\033[38;2;{r};{g};{b}m{line}\033[0m")
        else:
            print(line)
    if use_color:
        print(f"  \033[38;2;128;204;255m{subtitle}\033[0m\n")
    else:
        print(f"  {subtitle}\n")


@dataclass
class LiveMetrics:
    phase: str = "init"
    epoch: int = 0
    total_epochs: int = 1
    step: int = 0
    total_steps: int = 1
    loss: float = 0.0
    ema_loss: float = 0.0
    tok_per_sec: float = 0.0
    eta_sec: float = 0.0
    gpu_alloc_mb: float = 0.0
    gpu_reserved_mb: float = 0.0
    gpu_total_mb: float = 0.0
    ram_used_gb: float = 0.0
    ram_total_gb: float = 0.0
    note: str = ""


def sample_memory_snapshot() -> tuple[float, float, float, float, float]:
    """Return (gpu_alloc_mb, gpu_reserved_mb, gpu_total_mb, ram_used_gb, ram_total_gb)."""
    g_alloc = g_res = g_tot = 0.0
    if torch.cuda.is_available():
        g_alloc = torch.cuda.memory_allocated() / (1024**2)
        g_res = torch.cuda.memory_reserved() / (1024**2)
        _, total = torch.cuda.mem_get_info(0)
        g_tot = total / (1024**2)
    r_used = r_tot = 0.0
    if _HAS_PSUTIL:
        vm = psutil.virtual_memory()
        r_used = vm.used / (1024**3)
        r_tot = vm.total / (1024**3)
    return g_alloc, g_res, g_tot, r_used, r_tot


def _build_bar(step: int, total: int, width: int = 24) -> str:
    frac = min(max(step / max(total, 1), 0.0), 1.0)
    filled = int(round(frac * width))
    return "█" * filled + "░" * (width - filled) + f" {frac * 100:5.1f}%"


class TrainingMonitor:
    """Real-time terminal training monitor (uses Rich Live when available)."""

    def __init__(self, title: str = "FLFT Live Monitor", refresh_per_second: float = 4.0) -> None:
        self.title = title
        self.refresh_per_second = refresh_per_second
        self._console = Console() if _HAS_RICH else None
        self._live: Optional[Any] = None
        self._last_plain_print: float = 0.0
        self.history: List[LiveMetrics] = []

    def __enter__(self) -> "TrainingMonitor":
        if _HAS_RICH and self._console is not None and sys.stdout.isatty():
            self._live = Live(
                self._render_panel(LiveMetrics()),
                console=self._console,
                refresh_per_second=self.refresh_per_second,
                transient=False,
            )
            self._live.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._live is not None:
            self._live.__exit__(exc_type, exc, tb)
            self._live = None

    def _render_panel(self, m: LiveMetrics):
        tbl = Table.grid(padding=(0, 2))
        tbl.add_column(style="cyan", justify="right")
        tbl.add_column(style="white")

        bar = _build_bar(m.step, m.total_steps)
        tbl.add_row("Phase", f"[bold]{m.phase}[/bold]  (Epoch {m.epoch}/{m.total_epochs})")
        tbl.add_row("Progress", f"{bar}  ({m.step}/{m.total_steps})")
        tbl.add_row("Loss / EMA", f"{m.loss:.4f} / {m.ema_loss:.4f}")
        tbl.add_row("Speed / ETA", f"{m.tok_per_sec:,.1f} tok/s   ETA {m.eta_sec:.1f}s")
        if m.gpu_total_mb > 0:
            tbl.add_row(
                "GPU VRAM",
                f"{m.gpu_alloc_mb:,.1f} MB alloc | {m.gpu_reserved_mb:,.1f} MB res / {m.gpu_total_mb:,.0f} MB",
            )
        if m.ram_total_gb > 0:
            tbl.add_row("System RAM", f"{m.ram_used_gb:.2f} GB / {m.ram_total_gb:.2f} GB")
        if m.note:
            tbl.add_row("Status", m.note)
        return Panel(tbl, title=f"[bold blue]{self.title}[/bold blue]", border_style="bright_blue")

    def update(self, m: LiveMetrics, force_log: bool = False) -> None:
        self.history.append(m)
        if self._live is not None:
            self._live.update(self._render_panel(m))
            return

        now = time.perf_counter()
        if not force_log and (now - self._last_plain_print) < 0.75:
            return
        self._last_plain_print = now
        vram_str = (
            f"vram={m.gpu_alloc_mb:.0f}/{m.gpu_total_mb:.0f}MB"
            if m.gpu_total_mb > 0
            else "vram=cpu"
        )
        ram_str = f"ram={m.ram_used_gb:.1f}GB" if m.ram_total_gb > 0 else ""
        print(
            f"[{m.phase:<7}] E{m.epoch}/{m.total_epochs} "
            f"{m.step:>4}/{m.total_steps:<4} "
            f"loss={m.loss:.4f} (ema={m.ema_loss:.4f}) "
            f"{m.tok_per_sec:>7.1f}tok/s eta={m.eta_sec:>5.1f}s {vram_str} {ram_str}",
            flush=True,
        )
