"""Terminal IDS monitor: live CICFlowMeter flows on the left, model predictions on the right.

    sudo $(which python) interface/app.py -i eth0          # live traffic (raw sockets need root)
    python interface/app.py --pcap capture.pcap            # replay a capture, no root needed

Keys: p = predict the flows seen so far, c = clear, q = quit. Pick the model in the top bar.
Nothing is written to disk.
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import time
from datetime import datetime

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import DataTable, Footer, Header, Select, Static

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flows import FlowMonitor, to_model_features  # noqa: E402
from model_loader import MODEL_NAMES, LoadedModel, list_models, load_model  # noqa: E402

PROTOCOLS = {6: "TCP", 17: "UDP"}
MAX_LIVE_ROWS = 300
BENIGN = "Benign"


def _endpoint(ip, port) -> str:
    return f"{ip}:{port}"


class MonitorApp(App):
    TITLE = "MLIDS monitor"
    CSS = """
    #top { height: auto; max-height: 14; border: round $accent; padding: 0 1; }
    #model-select { width: 52; margin-right: 2; }
    #pipeline { width: 1fr; }
    #body { height: 1fr; }
    #left, #right { width: 1fr; border: round $primary; padding: 0 1; }
    .panel-title { text-style: bold; color: $accent; }
    #pred-summary { height: auto; margin-bottom: 1; }
    """
    BINDINGS = [("p", "predict", "Predict now"), ("c", "clear", "Clear"), ("q", "quit", "Quit")]

    def __init__(self, monitor: FlowMonitor, default_model: tuple[str, str]):
        super().__init__()
        self.monitor = monitor
        self.default_model = default_model
        self.model: LoadedModel | None = None
        self.requested = default_model

    # ---------------------------------------------------------------- layout
    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="top"):
            options = [
                (f"{MODEL_NAMES.get(model, model):<20} {experiment}", (experiment, model))
                for experiment, model in list_models()
            ]
            yield Select(options, value=self.default_model, allow_blank=False, id="model-select")
            yield Static("Loading model...", id="pipeline")
        with Horizontal(id="body"):
            with Vertical(id="left"):
                yield Static("Live traffic", classes="panel-title", id="live-title")
                yield DataTable(id="live", zebra_stripes=True, cursor_type="row")
            with Vertical(id="right"):
                yield Static("Predictions", classes="panel-title")
                yield Static("Press [b]p[/b] to classify the flows seen so far.", id="pred-summary")
                yield DataTable(id="predictions", zebra_stripes=True, cursor_type="row")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#live", DataTable).add_columns("State", "Start", "Source", "Destination", "Proto", "Pkts", "Bytes", "Dur (s)")
        self.query_one("#predictions", DataTable).add_columns("Source", "Destination", "Proto", "Prediction", "Conf")
        self.sub_title = self.monitor.source
        self.monitor.start()
        self.set_interval(1.0, self.refresh_live)
        self.load_selected_model(*self.default_model)

    # ---------------------------------------------------------------- top: model + pipeline
    def on_select_changed(self, event: Select.Changed) -> None:
        if event.value != Select.BLANK and event.value != self.requested:
            self.requested = event.value
            self.model = None
            self.load_selected_model(*event.value)

    @work(thread=True, exclusive=True, group="model")
    def load_selected_model(self, experiment: str, model_name: str) -> None:
        self.call_from_thread(self.query_one("#pipeline", Static).update, f"Loading {model_name} ({experiment})...")
        try:
            model = load_model(experiment, model_name)
        except Exception as error:  # e.g. a cuML model without a GPU
            self.call_from_thread(self.query_one("#pipeline", Static).update, f"[red]Could not load {model_name}: {error}[/red]")
            return
        self.model = model
        self.call_from_thread(self.query_one("#pipeline", Static).update, self.describe_pipeline(model))

    def describe_pipeline(self, model: LoadedModel) -> str:
        model_steps = " → ".join(name for name, _ in model.steps)
        details = "\n".join(f"      [dim]{name:<8}[/dim] {text}" for name, text in model.steps)
        return (
            f"[b]{model.title}[/b]   classes: {', '.join(model.classes)}\n"
            f"[b]1 Capture[/b]  scapy sniffs packets ({self.monitor.source})\n"
            f"[b]2 Flows[/b]    CICFlowMeter groups packets into flows and computes ~80 statistics\n"
            f"[b]3 Clean[/b]    same as the notebook: dataset column names, seconds → µs, -1 window flags,\n"
            f"           drop IPs / src port / timestamp, NaN & inf → 0  → {len(model.feature_names)} features\n"
            f"[b]4 Model[/b]    the .pkl pipeline: {model_steps}\n{details}"
        )

    # ---------------------------------------------------------------- left: live traffic
    def refresh_live(self) -> None:
        rows = self.monitor.snapshot()
        table = self.query_one("#live", DataTable)
        table.clear()
        for row in reversed(rows[-MAX_LIVE_ROWS:]):
            state = Text("open", style="yellow") if row["_status"] == "open" else Text("done", style="green")
            table.add_row(
                state,
                str(row.get("timestamp", ""))[-8:],
                _endpoint(row.get("src_ip"), row.get("src_port")),
                _endpoint(row.get("dst_ip"), row.get("dst_port")),
                PROTOCOLS.get(row.get("protocol"), str(row.get("protocol"))),
                str(row.get("tot_fwd_pkts", 0) + row.get("tot_bwd_pkts", 0)),
                str(row.get("totlen_fwd_pkts", 0) + row.get("totlen_bwd_pkts", 0)),
                f"{float(row.get('flow_duration', 0)):.2f}",
            )
        open_count = sum(row["_status"] == "open" for row in rows)
        uptime = int(time.time() - self.monitor.started_at)
        self.query_one("#live-title", Static).update(
            f"Live traffic   [dim]{self.monitor.packets:,} packets · {open_count} open · "
            f"{self.monitor.total_finished:,} finished flows · {uptime}s[/dim]"
        )

    # ---------------------------------------------------------------- right: predictions
    def action_predict(self) -> None:
        if self.model is None:
            self.notify("The model is still loading", severity="warning")
            return
        self.run_prediction(self.model)

    @work(thread=True, exclusive=True, group="predict")
    def run_prediction(self, model: LoadedModel) -> None:
        rows = self.monitor.snapshot()
        if not rows:
            self.call_from_thread(self.notify, "No flows captured yet", severity="warning")
            return
        started = time.time()
        try:
            features, missing = to_model_features(rows, model.feature_names)
            labels, confidence = model.predict(features)
        except Exception as error:
            self.call_from_thread(self.notify, f"Prediction failed: {error}", severity="error")
            return
        self.call_from_thread(self.show_predictions, model, rows, labels, confidence, missing, time.time() - started)

    def show_predictions(self, model, rows, labels, confidence, missing, seconds) -> None:
        table = self.query_one("#predictions", DataTable)
        table.clear()
        order = sorted(range(len(rows)), key=lambda i: (labels[i] == BENIGN, -(confidence[i] if confidence[i] == confidence[i] else 0)))
        for i in order:
            row = rows[i]
            style = "green" if labels[i] == BENIGN else "bold red"
            table.add_row(
                _endpoint(row.get("src_ip"), row.get("src_port")),
                _endpoint(row.get("dst_ip"), row.get("dst_port")),
                PROTOCOLS.get(row.get("protocol"), str(row.get("protocol"))),
                Text(labels[i], style=style),
                "-" if confidence[i] != confidence[i] else f"{confidence[i]:.2f}",
            )
        counts: dict[str, int] = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        count_text = " · ".join(
            f"[{'green' if name == BENIGN else 'red'}]{name} {count}[/]" for name, count in sorted(counts.items(), key=lambda kv: -kv[1])
        )
        summary = (
            f"{datetime.now():%H:%M:%S}  {len(rows)} flows with {model.title}  ({seconds:.2f}s)\n{count_text}"
        )
        if missing:
            summary += f"\n[yellow]not given by CICFlowMeter, set to 0: {', '.join(missing)}[/yellow]"
        self.query_one("#pred-summary", Static).update(summary)

    def action_clear(self) -> None:
        with self.monitor._lock:
            self.monitor.finished.clear()
        self.query_one("#predictions", DataTable).clear()
        self.query_one("#pred-summary", Static).update("Cleared. Press [b]p[/b] to classify the flows seen so far.")

    def on_unmount(self) -> None:
        self.monitor.stop()


def _can_sniff() -> bool:
    try:
        socket.socket(socket.AF_PACKET, socket.SOCK_RAW).close()
        return True
    except PermissionError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("-i", "--iface", help="network interface to sniff (default: scapy's default interface)")
    source.add_argument("--pcap", help="replay a .pcap / .pcapng file instead of live traffic")
    parser.add_argument("--experiment", default="binary_wout-smote_wout-pca", help="folder in trained-models/")
    parser.add_argument("--model", default="xgb", help="knn, svm, rf, xgb or logreg")
    args = parser.parse_args()

    models = list_models()
    if not models:
        sys.exit("No models found in trained-models/")
    default = (args.experiment, args.model)
    if default not in models:
        print(f"{args.model} in {args.experiment} not found, using {models[0][1]} in {models[0][0]}")
        default = models[0]

    if not args.pcap and not _can_sniff():
        sys.exit(
            "Live capture needs raw-socket permission. Run it with sudo:\n"
            f"  sudo {sys.executable} {' '.join(sys.argv)}\n"
            "or replay a capture file with --pcap FILE."
        )

    MonitorApp(FlowMonitor(interface=args.iface, pcap=args.pcap), default).run()


if __name__ == "__main__":
    main()
