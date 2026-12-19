"""One-Hz nvidia-smi and host-memory observations; standard library only."""
import csv
import json
import os
import subprocess
import threading
import time
from pathlib import Path

QUERY = ['uuid', 'utilization.gpu', 'utilization.memory', 'memory.used', 'memory.total',
         'power.draw', 'temperature.gpu', 'clocks.sm', 'clocks.mem']
FIELDS = ['unix_ns', 'gpu_uuid', 'gpu_util_pct', 'memory_util_pct', 'gpu_memory_used_mib',
          'gpu_memory_total_mib', 'power_w', 'temperature_c', 'sm_clock_mhz', 'memory_clock_mhz',
          'host_mem_available_kib', 'host_swap_free_kib', 'host_load_1m']

def snapshot_server(server, folder):
    """Capture the actual process invocation and a nonsecret serving-env allowlist."""
    pid = getattr(server, 'pid', None)
    if pid is None:
        raise RuntimeError('No server process identity to snapshot')
    proc = Path('/proc') / str(pid)
    args = [v.decode() for v in (proc / 'cmdline').read_bytes().split(b'\0') if v]
    env = dict(v.split(b'=', 1) for v in (proc / 'environ').read_bytes().split(b'\0') if b'=' in v)
    names = ('VLLM_USE_V1', 'VLLM_ATTENTION_BACKEND', 'VLLM_ENGINE_ITERATION_TIMEOUT_S',
             'VLLM_SERVER_DEV_MODE', 'VLLM_TORCH_PROFILER_DIR', 'OMP_NUM_THREADS')
    record = dict(pid=pid, argv=args, environment={name:env[name.encode()].decode() for name in names if name.encode() in env},
                  observed_unix_ns=time.time_ns(), server_log=str(server.log), cache_mode=server.mode)
    (Path(folder) / 'server_process.json').write_text(json.dumps(record, indent=2)+'\n')

def query():
    r = subprocess.run(['nvidia-smi', '--query-gpu=' + ','.join(QUERY),
                        '--format=csv,noheader,nounits'], capture_output=True, text=True,
                       timeout=8, check=True)
    data = list(csv.reader(r.stdout.splitlines()))
    if len(data) != 1 or len(data[0]) != len(QUERY):
        raise RuntimeError('This acquisition requires one visible GPU with the documented query fields')
    values = [x.strip() for x in data[0]]
    # Missing optional power/clock values remain literal N/A. Core fields must be numeric.
    for i in (1, 2, 3, 4):
        float(values[i])
    mem = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k, v = line.split(':', 1)
        mem[k] = v.strip().split()[0]
    return [time.time_ns(), *values, mem.get('MemAvailable'), mem.get('SwapFree'), os.getloadavg()[0]]

class Telemetry:
    def __init__(self, folder, interval=1.0):
        self.folder = Path(folder)
        self.interval = interval
        self.stop = threading.Event()
        self.samples = []
        self.errors = []

    def sample(self):
        try:
            row = query()
            self.samples.append(row)
            self.writer.writerow(row)
            self.file.flush()
        except Exception as e:
            self.errors.append({'unix_ns': time.time_ns(), 'error': repr(e)})

    def loop(self):
        while not self.stop.wait(self.interval):
            self.sample()

    def __enter__(self):
        self.started = time.time_ns()
        self.file = (self.folder / 'resource_samples.csv').open('w', newline='')
        self.writer = csv.writer(self.file)
        self.writer.writerow(FIELDS)
        self.sample()
        if not self.samples:
            self.file.close()
            raise RuntimeError('GPU resource sampling failed before requests: ' + repr(self.errors))
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, kind, value, tb):
        self.stop.set()
        self.thread.join(timeout=12)
        if self.thread.is_alive():
            raise RuntimeError('Resource sampler did not stop')
        self.sample()
        self.file.close()
        ended = time.time_ns()
        stamps = [r[0] for r in self.samples]
        summary = dict(start_unix_ns=self.started, end_unix_ns=ended,
                       interval_requested_s=self.interval, sample_count=len(stamps),
                       first_sample_unix_ns=min(stamps), last_sample_unix_ns=max(stamps),
                       max_gap_s=max([(b-a)/1e9 for a,b in zip(stamps, stamps[1:])] or [0]),
                       errors=self.errors, scope='Whole replay including dispatch; nvidia-smi sampled device counters, not Nsight counters',
                       timing_effect='Identical sampler enabled for both cache modes; sampling has small unquantified overhead',
                       units=dict(gpu_memory='MiB', host_memory='KiB', power='W', temperature='C', clocks='MHz'))
        (self.folder / 'resource_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        if kind is None and (self.errors or summary['max_gap_s'] > 10):
            raise RuntimeError('Incomplete resource observations; inspect resource_summary.json')
