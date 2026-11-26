"""circuitreel: record attention rows and head ablations across training; replay them offline."""
from .tap import AttentionTap, MLPTap, attention_row
from .recorder import Recorder, log_steps
from .direct import DirectReadout, DirectReadoutError
from .snapshots import SnapshotWriter, SpoolError, SpoolProber
from .offline import log_metrics, watch
from .format import validate_run, upgrade_run, RunFormatError, FORMAT_NAME, FORMAT_VERSION
from .export import render_dashboard, render_html, write_dashboard, write_html

__all__ = ["AttentionTap", "MLPTap", "attention_row", "Recorder", "log_steps", "DirectReadout", "DirectReadoutError", "SnapshotWriter", "SpoolProber", "SpoolError", "watch", "log_metrics", "validate_run", "upgrade_run", "RunFormatError",
           "FORMAT_NAME", "FORMAT_VERSION", "render_html", "write_html", "render_dashboard", "write_dashboard"]
__version__ = "0.1.0"
