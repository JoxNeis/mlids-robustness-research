"""Terminal IDS monitor: live CICFlowMeter flows on the left, model predictions on the right.

    interface/run.sh          # opens a setup screen: pick the capture source and the model there

Keys: p = predict the flows seen so far, c = clear, s = setup (source / model), q = quit.
The model can also be switched in the top bar while monitoring. Nothing is written to disk.

Optional flags skip the setup screen: --iface eth0 | --pcap FILE, --experiment NAME, --model NAME.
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
from textual.message import Message
from textual.screen import Screen
from textual.widgets import Button, DataTable, Footer, Header, Input, Label, Select, Static

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flows import FlowMonitor, to_model_features  # noqa: E402
from model_loader import (  # noqa: E402
    MODEL_NAMES,
    LoadedModel,
    list_models,
    load_model,
    read_classes,
    split_experiment,
)

PROTOCOLS = {6: "TCP", 17: "UDP"}
MAX_LIVE_ROWS = 300
BENIGN = "Benign"
DEFAULT_CHOICE = ("binary_wout-smote_wout-pca", "xgb")
KIND_DESCRIPTIONS = {
    "binary": "Benign vs Attack",
    "minimized": "attacks grouped into families",
    "original": "every original CSE-CIC-IDS2018 label",
}

Source = tuple[str, str]  # ("iface", name) or ("pcap", path)
Choice = tuple[str, str]  # (experiment, model)


def _endpoint(ip, port) -> str:
    return f"{ip}:{port}"


def can_sniff() -> bool:
    try:
        socket.socket(socket.AF_PACKET, socket.SOCK_RAW).close()
        return True
    except PermissionError:
        return False


def list_interfaces() -> list[str]:
    try:
        names = sorted(os.listdir("/sys/class/net"))
    except OSError:
        return []
    return sorted(names, key=lambda name: name == "lo")  # loopback last


def describe_source(source: Source) -> str:
    kind, value = source
    return f"interface {value}" if kind == "iface" else f"pcap {os.path.basename(value)}"


# ---------------------------------------------------------------------------- model picker
class ModelPicker(Vertical):
    """Three dropdowns built from trained-models/: kind -> SMOTE/PCA settings -> model."""

    class Chosen(Message):
        def __init__(self, picker: "ModelPicker", experiment: str, model: str):
            super().__init__()
            self.picker = picker
            self.experiment = experiment
            self.model = model

    def __init__(self, choice: Choice, **kwargs):
        super().__init__(**kwargs)
        self.models = list_models()
        if choice not in self.models:
            choice = self.models[0]
        self.choice = choice
        self._model_experiment = choice[0]  # the experiment the model dropdown currently lists

    # options -------------------------------------------------------------
    def _experiments(self, kind: str | None = None) -> list[str]:
        experiments = sorted({experiment for experiment, _ in self.models})
        return [e for e in experiments if kind is None or split_experiment(e)[0] == kind]

    def _kind_options(self) -> list[tuple[str, str]]:
        options = []
        for kind in dict.fromkeys(split_experiment(e)[0] for e in self._experiments()):
            classes = read_classes(self._experiments(kind)[0])
            options.append((f"{kind} · {len(classes)} classes", kind))
        return options

    def _variant_options(self, kind: str) -> list[tuple[str, str]]:
        return [(split_experiment(e)[1], e) for e in self._experiments(kind)]

    def _model_options(self, experiment: str) -> list[tuple[str, str]]:
        return [(MODEL_NAMES.get(m, m), m) for e, m in self.models if e == experiment]

    # layout --------------------------------------------------------------
    def compose(self) -> ComposeResult:
        experiment, model = self.choice
        kind, _ = split_experiment(experiment)
        with Horizontal(classes="picker-row"):
            yield Label("Kind", classes="picker-label")
            yield Select(self._kind_options(), value=kind, allow_blank=False, classes="kind")
        with Horizontal(classes="picker-row"):
            yield Label("Settings", classes="picker-label")
            yield Select(self._variant_options(kind), value=experiment, allow_blank=False, classes="variant")
        with Horizontal(classes="picker-row"):
            yield Label("Model", classes="picker-label")
            yield Select(self._model_options(experiment), value=model, allow_blank=False, classes="model")

    def _selects(self) -> tuple[Select, Select, Select]:
        return self.query_one(".kind", Select), self.query_one(".variant", Select), self.query_one(".model", Select)

    def on_select_changed(self, event: Select.Changed) -> None:
        event.stop()
        kind_select, variant_select, model_select = self._selects()
        if split_experiment(variant_select.value)[0] != kind_select.value:
            variant_select.set_options(self._variant_options(kind_select.value))
        experiment = variant_select.value
        if experiment != self._model_experiment:
            previous = model_select.value
            options = self._model_options(experiment)
            model_select.set_options(options)
            if previous in [value for _, value in options]:
                model_select.value = previous  # keep e.g. XGBoost when only the settings change
            self._model_experiment = experiment
        choice = (experiment, model_select.value)
        if choice != self.choice:
            self.choice = choice
            self.post_message(self.Chosen(self, *choice))

    def set_choice(self, choice: Choice) -> None:
        """Show a choice without announcing it again."""
        experiment, model = choice
        kind_select, variant_select, model_select = self._selects()
        self.choice = choice
        kind_select.value = split_experiment(experiment)[0]
        variant_select.set_options(self._variant_options(kind_select.value))
        variant_select.value = experiment
        model_select.set_options(self._model_options(experiment))
        model_select.value = model
        self._model_experiment = experiment


# ---------------------------------------------------------------------------- setup screen
class SetupScreen(Screen):
    """Pick the capture source and the model, then start."""

    BINDINGS = [("escape", "back", "Back")]

    def __init__(self, choice: Choice, source: Source | None, can_go_back: bool):
        super().__init__()
        self.choice = choice
        self.source = source
        self.can_go_back = can_go_back
        self.sniff_ok = can_sniff()

    def compose(self) -> ComposeResult:
        options = []
        for name in list_interfaces():
            suffix = "" if self.sniff_ok else "   (needs sudo)"
            options.append((f"Live traffic on {name}{suffix}", ("iface", name)))
        options.append(("Replay a .pcap / .pcapng file", ("pcap", "")))

        if self.source and self.source[0] == "iface":
            value = self.source
        elif self.source or not self.sniff_ok or len(options) == 1:
            value = ("pcap", "")
        else:
            value = options[0][1]

        with Vertical(id="setup"):
            yield Static("[b]MLIDS monitor[/b]   choose what to watch and which model predicts", id="setup-title")
            yield Label("Capture from", classes="setup-label")
            yield Select(options, value=value, allow_blank=False, id="source")
            yield Input(
                value=self.source[1] if self.source and self.source[0] == "pcap" else "",
                placeholder="path to a .pcap / .pcapng file",
                id="pcap-path",
            )
            if not self.sniff_ok:
                yield Static(
                    "[yellow]Live capture needs root. Start it with [b]interface/run.sh[/b] "
                    "(it asks for your sudo password).[/yellow]",
                    id="source-note",
                )
            yield Label("Model", classes="setup-label")
            yield ModelPicker(self.choice, id="setup-picker")
            yield Static(id="setup-classes")
            yield Button("Start monitoring", variant="primary", id="start")
        yield Footer()

    def on_mount(self) -> None:
        self._toggle_pcap_input()
        self._show_classes(self.choice[0])

    def _toggle_pcap_input(self) -> None:
        is_pcap = self.query_one("#source", Select).value[0] == "pcap"
        self.query_one("#pcap-path", Input).display = is_pcap

    def _show_classes(self, experiment: str) -> None:
        kind, settings = split_experiment(experiment)
        classes = read_classes(experiment)
        self.query_one("#setup-classes", Static).update(
            f"[b]{kind}[/b] ({KIND_DESCRIPTIONS.get(kind, '')}), {settings}\n[dim]predicts: {', '.join(classes)}[/dim]"
        )

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "source":
            self._toggle_pcap_input()

    def on_model_picker_chosen(self, message: ModelPicker.Chosen) -> None:
        message.stop()
        self._show_classes(message.experiment)

    def on_input_submitted(self, _: Input.Submitted) -> None:
        self._start()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "start":
            self._start()

    def _start(self) -> None:
        kind, name = self.query_one("#source", Select).value
        if kind == "iface" and not self.sniff_ok:
            self.notify("Live capture needs root: quit (q) and start with interface/run.sh", severity="error")
            return
        if kind == "pcap":
            name = os.path.expanduser(self.query_one("#pcap-path", Input).value.strip())
            if not os.path.isfile(name):
                self.notify(f"No file at {name or '(empty path)'}", severity="error")
                return
        self.dismiss(((kind, name), self.query_one("#setup-picker", ModelPicker).choice))

    def action_back(self) -> None:
        if self.can_go_back:
            self.dismiss(None)


# ---------------------------------------------------------------------------- main screen
class MonitorApp(App):
    TITLE = "MLIDS monitor"
    CSS = """
    #top { height: auto; border: round $accent; padding: 0 1; }
    #main-picker { width: 62; margin-right: 2; }
    ModelPicker { height: auto; }
    .picker-row { height: 3; }
    .picker-label { width: 9; padding-top: 1; color: $text-muted; }
    ModelPicker Select { width: 1fr; }
    #pipeline { width: 1fr; }
    #body { height: 1fr; }
    #left, #right { width: 1fr; border: round $primary; padding: 0 1; }
    .panel-title { text-style: bold; color: $accent; }
    #pred-summary { height: auto; margin-bottom: 1; }

    SetupScreen { align: center middle; }
    #setup { width: 96; height: auto; border: round $accent; padding: 1 2; }
    .setup-label { margin-top: 1; text-style: bold; }
    #source-note, #setup-classes { margin-top: 1; }
    #start { margin-top: 1; width: 100%; }
    """
    BINDINGS = [
        ("p", "predict", "Predict now"),
        ("c", "clear", "Clear"),
        ("s", "setup", "Source / model"),
        ("q", "quit", "Quit"),
    ]

    def __init__(self, choice: Choice, source: Source | None = None):
        super().__init__()
        self.choice = choice
        self.source = source
        self.monitor: FlowMonitor | None = None
        self.model: LoadedModel | None = None

    # ---------------------------------------------------------------- layout
    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="top"):
            yield ModelPicker(self.choice, id="main-picker")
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
        self.choice = self.query_one("#main-picker", ModelPicker).choice  # in case the default was missing
        self.query_one("#live", DataTable).add_columns("State", "Start", "Source", "Destination", "Proto", "Pkts", "Bytes", "Dur (s)")
        self.query_one("#predictions", DataTable).add_columns("Source", "Destination", "Proto", "Prediction", "Conf")
        self.set_interval(1.0, self.refresh_live)
        if self.source:
            self.start_capture(self.source)
            self.load_selected_model(*self.choice)
        else:
            self.push_screen(SetupScreen(self.choice, None, can_go_back=False), self.on_setup_done)

    # ---------------------------------------------------------------- setup + capture
    def check_action(self, action: str, parameters: tuple) -> bool | None:
        # the monitor keys do nothing on the setup screen, so they are hidden there
        if action in ("predict", "clear", "setup") and isinstance(self.screen, SetupScreen):
            return False
        return True

    def action_setup(self) -> None:
        self.push_screen(SetupScreen(self.choice, self.source, can_go_back=True), self.on_setup_done)

    def on_setup_done(self, result: tuple[Source, Choice] | None) -> None:
        if result is None:
            return
        source, choice = result
        if source != self.source or self.monitor is None:
            self.start_capture(source)
        if choice != self.choice or self.model is None:
            self.query_one("#main-picker", ModelPicker).set_choice(choice)
            self.choice = choice
            self.load_selected_model(*choice)

    def start_capture(self, source: Source) -> None:
        if self.monitor:
            self.monitor.stop()
        kind, value = source
        self.source = source
        self.monitor = FlowMonitor(interface=value if kind == "iface" else None, pcap=value if kind == "pcap" else None)
        self.monitor.start()
        self.sub_title = describe_source(source)
        self.query_one("#live", DataTable).clear()
        self.query_one("#predictions", DataTable).clear()
        self.query_one("#pred-summary", Static).update("Press [b]p[/b] to classify the flows seen so far.")
        self.update_pipeline()

    # ---------------------------------------------------------------- top: model + pipeline
    def on_model_picker_chosen(self, message: ModelPicker.Chosen) -> None:
        self.choice = (message.experiment, message.model)
        self.load_selected_model(*self.choice)

    @work(thread=True, exclusive=True, group="model")
    def load_selected_model(self, experiment: str, model_name: str) -> None:
        self.model = None
        pipeline = self.query_one("#pipeline", Static)
        self.call_from_thread(pipeline.update, f"Loading {MODEL_NAMES.get(model_name, model_name)} ({experiment})...")
        try:
            model = load_model(experiment, model_name)
        except Exception as error:  # e.g. a cuML model without a GPU
            self.call_from_thread(pipeline.update, f"[red]Could not load {model_name} ({experiment}): {error}[/red]")
            return
        if (experiment, model_name) != self.choice:
            return  # another model was picked while this one loaded
        self.model = model
        self.call_from_thread(self.update_pipeline)

    def update_pipeline(self) -> None:
        model = self.model
        if model is None:
            return
        source = describe_source(self.source) if self.source else "not started"
        model_steps = " → ".join(name for name, _ in model.steps)
        details = "\n".join(f"      [dim]{name:<8}[/dim] {text}" for name, text in model.steps)
        classes = ", ".join(model.classes) if len(model.classes) <= 6 else f"{len(model.classes)} classes"
        self.query_one("#pipeline", Static).update(
            f"[b]{model.title}[/b]   predicts: {classes}\n"
            f"[b]1 Capture[/b]  scapy sniffs packets ({source})\n"
            f"[b]2 Flows[/b]    CICFlowMeter groups packets into flows and computes ~80 statistics\n"
            f"[b]3 Clean[/b]    same as the notebook: dataset column names, seconds → µs, -1 window flags,\n"
            f"           drop IPs / src port / timestamp, NaN & inf → 0  → {len(model.feature_names)} features\n"
            f"[b]4 Model[/b]    the .pkl pipeline: {model_steps}\n{details}"
        )

    # ---------------------------------------------------------------- left: live traffic
    def refresh_live(self) -> None:
        if self.monitor is None:
            return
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
        if self.monitor is None:
            self.notify("Nothing is being captured yet: press s to pick a source", severity="warning")
            return
        if self.model is None:
            self.notify("The model is still loading", severity="warning")
            return
        self.run_prediction(self.model, self.monitor)

    @work(thread=True, exclusive=True, group="predict")
    def run_prediction(self, model: LoadedModel, monitor: FlowMonitor) -> None:
        rows = monitor.snapshot()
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
        summary = f"{datetime.now():%H:%M:%S}  {len(rows)} flows with {model.title}  ({seconds:.2f}s)\n{count_text}"
        if missing:
            summary += f"\n[yellow]not given by CICFlowMeter, set to 0: {', '.join(missing)}[/yellow]"
        self.query_one("#pred-summary", Static).update(summary)

    def action_clear(self) -> None:
        if self.monitor:
            with self.monitor._lock:
                self.monitor.finished.clear()
        self.query_one("#predictions", DataTable).clear()
        self.query_one("#pred-summary", Static).update("Cleared. Press [b]p[/b] to classify the flows seen so far.")

    def on_unmount(self) -> None:
        if self.monitor:
            self.monitor.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("-i", "--iface", help="sniff this interface right away, without the setup screen")
    source.add_argument("--pcap", help="replay this capture right away, without the setup screen")
    parser.add_argument("--experiment", default=DEFAULT_CHOICE[0], help="folder in trained-models/")
    parser.add_argument("--model", default=DEFAULT_CHOICE[1], help="knn, svm, rf, xgb or logreg")
    args = parser.parse_args()

    if not list_models():
        sys.exit("No models found in trained-models/")
    if args.iface and not can_sniff():
        sys.exit("Live capture needs root: start it with interface/run.sh")

    start_source = ("iface", args.iface) if args.iface else ("pcap", args.pcap) if args.pcap else None
    MonitorApp((args.experiment, args.model), start_source).run()


if __name__ == "__main__":
    main()
