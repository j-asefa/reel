"""Optional integrations; third-party libraries are imported only when used.

Trackers (``Recorder(..., sinks=[...])``):
    from circuitreel.integrations import WandbSink, TrackioSink, TensorBoardSink
Trainers:
    from circuitreel.integrations.hf import HFCircuitreelCallback
    from circuitreel.integrations.lightning import LightningCircuitreelCallback
"""
from .trackers import PREFIX, MlflowSink, Sink, TensorBoardSink, TrackioSink, WandbSink, run_record, send_record

__all__ = ["PREFIX", "Sink", "WandbSink", "TrackioSink", "TensorBoardSink", "MlflowSink", "run_record", "send_record"]
