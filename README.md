# optical-link-validator

An automated optical and network link validation harness for verifying L2 throughput, frame loss, latency, bit error rate (BER), and auto-negotiation behavior across 1G through 400G Ethernet links.

All tests run in **mock mode by default**, so the full suite executes in CI environments without physical hardware.  Setting `OPTICAL_REAL_HW=1` enables live hardware paths.

---

## Project layout

```
optical-link-validator/
├── src/
│   ├── traffic_gen/
│   │   ├── packet_generator.py   # Raw Ethernet frame construction, CRC32
│   │   ├── frame_builder.py      # Builder pattern for ETHERNET_II/VLAN/JUMBO/PAUSE
│   │   └── ixia_interface.py     # IXIA-style traffic generator (socket/mock)
│   ├── link/
│   │   ├── link_manager.py       # Interface lifecycle (DOWN/TRAINING/UP/READY)
│   │   ├── ber_analyzer.py       # BER measurement and error injection
│   │   └── negotiation.py        # Auto-negotiation state machine (1G-400G)
│   ├── reporting/
│   │   ├── report_generator.py   # Result accumulation and JSON export
│   │   └── html_report.py        # Self-contained HTML report with charts
│   └── utils/
│       ├── socket_driver.py      # AF_PACKET raw socket driver + mock loopback
│       └── config.py             # YAML config loader with dataclass validation
├── tests/
│   ├── conftest.py               # Shared fixtures (mock interface, traffic gen, config)
│   ├── test_throughput.py        # Line-rate throughput tests (64B-9000B)
│   ├── test_frame_loss.py        # RFC 2544 frame loss sweep + binary search
│   ├── test_latency.py           # Latency percentile tests (p50/p99/max)
│   ├── test_ber.py               # BER injection, detection, and threshold tests
│   └── test_link_negotiation.py  # Speed negotiation, fallback, reset recovery
├── config/
│   └── test_config.yaml          # Interface params, thresholds, test durations
├── requirements.txt
├── pytest.ini
└── README.md
```

---

## Installation

Requires Python 3.11 or later.

```bash
cd optical-link-validator
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Running the tests

Run the entire suite in mock mode (no hardware needed):

```bash
pytest
```

Run a specific test file:

```bash
pytest tests/test_throughput.py -v
pytest tests/test_ber.py -v
```

Run a specific frame size:

```bash
pytest tests/test_throughput.py -k "1518B"
```

Run tests that exclude slow tests:

```bash
pytest -m "not slow"
```

### Output reports

After a test run, HTML and JSON reports are written to `./reports/`:

```
reports/
├── combined_report.html
└── combined_report.json
```

---

## Configuration

Edit `config/test_config.yaml` to customize test parameters.  Key options:

| Field | Default | Description |
|---|---|---|
| `interface.name` | `eth0` | Interface under test |
| `interface.speed_gbps` | `100.0` | Link speed in Gbps |
| `interface.mock_mode` | `true` | Software simulation vs. real hardware |
| `thresholds.min_throughput_fraction` | `0.999` | Minimum acceptable throughput (99.9%) |
| `thresholds.max_frame_loss_rate` | `0.00001` | Maximum frame loss (0.001%) |
| `thresholds.max_latency_p99_us` | `50.0` | p99 latency threshold (microseconds) |
| `thresholds.max_ber` | `1e-12` | Maximum BER for a clean link |
| `traffic.frame_sizes` | `[64,...,9000]` | Wire frame sizes to test |
| `traffic.throughput_duration_seconds` | `5.0` | Duration per throughput test step |
| `traffic.reset_cycle_count` | `10` | Link reset cycles for recovery test |

---

## Running on real hardware

1. Set `mock_mode: false` in `config/test_config.yaml`.
2. Set the correct interface names (`interface.name` and `interface.peer_name`).
3. Run with elevated privileges (raw socket access requires `CAP_NET_RAW`):

```bash
sudo OPTICAL_REAL_HW=1 pytest
```

The socket driver uses `AF_PACKET / SOCK_RAW` on Linux.  The link manager delegates to `ip link` for interface control.  BER measurement reads PHY counters via `ethtool`.

---

## Architecture

### Traffic generation

`PacketGenerator` builds raw Ethernet frames byte-by-byte, embedding a sequence number for loss detection.  `FrameBuilder` wraps it in a fluent API supporting Ethernet II, 802.1Q VLAN-tagged, jumbo, and IEEE 802.3x PAUSE frames.

`IxiaInterface` simulates an IXIA chassis using background threads.  Each stream runs a tight loop computing frames-per-second from the configured line rate and frame size, with Poisson-distributed loss events.

### Link management

`LinkInterface` implements a state machine (DOWN -> TRAINING -> UP -> READY) with realistic timing in mock mode, or delegates to `ip link` in live mode.

### BER analysis

`BERAnalyzer` uses a Poisson process to simulate error injection: given `ber_target` and the number of bits in each sampling window, it draws error counts from `Poisson(lambda = ber * bits)`.  The resulting measured BER closely approximates the target for window sizes large enough to collect multiple expected errors.

### Auto-negotiation

`LinkNegotiator` implements the IEEE 802.3 Clause 28/37 state machine (IDLE -> ADVERTISING -> DETECTING -> RESOLVING -> TRAINING -> COMPLETE).  Fallback walks down the speed ladder from the requested speed to 1G.

### Reporting

`ReportGenerator` accumulates `TestResult` objects and produces a structured JSON report.  `HTMLReportRenderer` renders it as a self-contained HTML file with inline CSS, summary cards, an ASCII-art throughput bar chart, and a per-test results table with pass/fail badges.

---

## Dependencies

| Package | Purpose |
|---|---|
| `pytest` | Test runner and parametrize framework |
| `pytest-asyncio` | Async test support (future async tests) |
| `pyyaml` | YAML configuration parsing |
| `scapy` | Optional packet crafting (not required for mock mode) |
| `rich` | Terminal output formatting |
| `jinja2` | Template engine (available for custom HTML extensions) |
| `dataclasses-json` | JSON serialization for dataclass configs |
