"""Owned broker for two standard LPC consumer threads in one GPU process.

Importing this module does not import torch or load a model. The explicit CLI
starts two published prediction workers on one shared FIFO, prewarms each model
outside measurement, then stages current-request features. Only the first real
scheduler activation queues a job. resolve never waits for a model
result: its first ready/pending decision is atomically frozen for all TP ranks.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import queue
import signal
import socket
import socketserver
import threading
import time

MAX_LINE = 4 * 1024 * 1024


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def rpc(path, payload, timeout=15):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout)
        client.connect(str(path))
        stream = client.makefile('rwb')
        stream.write(json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode() + b'\n')
        stream.flush()
        line = stream.readline(MAX_LINE + 1)
    if not line or len(line) > MAX_LINE or not line.endswith(b'\n'):
        raise RuntimeError('LPC broker returned no bounded complete JSON response')
    result = json.loads(line)
    if result.get('status') == 'error':
        raise RuntimeError(f"LPC broker error: {result.get('error')}")
    return result


def validate_request(request):
    required = {'request_id', 'session_id', 'current_turn', 'conversation_input'}
    if not isinstance(request, dict) or set(request) != required:
        raise ValueError('LPC prediction needs exactly the current-request service fields')
    for key in ('request_id', 'session_id'):
        if not isinstance(request[key], str) or not request[key]:
            raise ValueError(f'LPC prediction needs a nonempty {key}')
    if type(request['current_turn']) is not int or request['current_turn'] < 0:
        raise ValueError('LPC prediction needs a nonnegative current user-turn index')
    if not isinstance(request['conversation_input'], str):
        raise ValueError('LPC conversation preprocessing must produce text')
    return request


class BrokerState:
    """Transport state; the model/policy implementation stays in author modules."""
    def __init__(self, request_queue, *, worker_pid=None, device='cuda:0', provenance=None):
        self.request_queue = request_queue
        self.worker_pid = worker_pid
        self.device = device
        self.provenance = provenance
        self.lock = threading.RLock()
        self.ready = False
        self.fatal_error = None
        self.jobs = {}
        self.epoch = 0
        self.counters = self._zero_counters()

    @staticmethod
    def _zero_counters():
        return dict.fromkeys(('submitted_requests', 'staged_requests', 'duplicate_submissions',
                              'activation_calls', 'unique_activated', 'duplicate_activations', 'completed_predictions',
                              'prediction_errors', 'resolve_calls', 'resolved_requests',
                              'ready_at_first_resolve', 'pending_at_first_resolve', 'repeated_resolves'), 0)

    def mark_ready(self):
        with self.lock:
            self.ready = True

    def fail(self, error):
        with self.lock:
            self.fatal_error = str(error)

    def _check_ready(self):
        if self.fatal_error:
            raise RuntimeError(self.fatal_error)
        if not self.ready:
            raise RuntimeError('LPC predictor is not loaded and prewarmed')

    def submit(self, request):
        request = validate_request(request)
        encoded = json.dumps(request, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()
        signature = hashlib.sha256(encoded).hexdigest()
        job_id = request['request_id']
        with self.lock:
            self._check_ready()
            previous = self.jobs.get(job_id)
            if previous is not None:
                if previous['signature'] != signature:
                    raise ValueError('LPC duplicate job id has different current-request input')
                self.counters['duplicate_submissions'] += 1
                return {'status': 'duplicate', 'job_id': job_id,
                        'prediction_complete': previous['result'] is not None,
                        'resolution_frozen': previous['frozen'] is not None}
            self.jobs[job_id] = {'signature': signature, 'session_id': request['session_id'],
                                 'current_turn': request['current_turn'], 'result': None, 'frozen': None,
                                 'request': dict(request), 'activated': False}
            self.counters['submitted_requests'] += 1
            self.counters['staged_requests'] += 1
            return {'status': 'staged', 'job_id': job_id}

    def activate(self, job_id):
        if not isinstance(job_id, str) or not job_id:
            raise ValueError('LPC activation needs the current staged job id')
        with self.lock:
            self._check_ready()
            job = self.jobs.get(job_id)
            if job is None:
                raise ValueError('LPC activation has no staged current-request features')
            self.counters['activation_calls'] += 1
            if job['activated']:
                self.counters['duplicate_activations'] += 1
                return {'status': 'duplicate', 'job_id': job_id, 'prediction_complete': job['result'] is not None}
            try:
                # The published enqueue point is the first real scheduler
                # admission. Staging features in the frontend never predicts.
                self.request_queue.put_nowait(job['request'])
            except Exception:
                raise
            job['activated'] = True
            job['request'] = None
            self.counters['unique_activated'] += 1
            return {'status': 'activated', 'job_id': job_id}

    def complete(self, response):
        with self.lock:
            job_id = response.get('request_id')
            job = self.jobs.get(job_id)
            if job is None and response.get('status') == 'error':
                self.counters['prediction_errors'] += 1
                self.fail(f"LPC author consumer failed: {response.get('error')}")
                return
            if job is None or not job['activated'] or job['result'] is not None:
                self.fail('LPC predictor returned an unknown or duplicate completed job')
                return
            if response.get('status') == 'error':
                self.counters['prediction_errors'] += 1
                job['result'] = dict(response)
                self.fail(f"LPC author worker prediction failed: {response.get('error')}")
                return
            probability = response.get('prob_has_next')
            if (response.get('status') != 'complete' or type(probability) not in (int, float)
                    or not math.isfinite(probability) or not 0 <= probability <= 1
                    or response.get('session_id') != job['session_id']
                    or response.get('current_turn') != job['current_turn']):
                self.counters['prediction_errors'] += 1
                self.fail('LPC author worker returned invalid probability or current-request identity')
                return
            job['result'] = dict(response)
            self.counters['completed_predictions'] += 1

    def resolve(self, job_id):
        if not isinstance(job_id, str) or not job_id:
            raise ValueError('LPC resolve needs a nonempty job id')
        with self.lock:
            self._check_ready()
            job = self.jobs.get(job_id)
            if job is None or not job['activated']:
                raise ValueError('LPC resolve has no activated current-request job')
            self.counters['resolve_calls'] += 1
            if job['frozen'] is not None:
                self.counters['repeated_resolves'] += 1
                return dict(job['frozen'])
            result = job['result']
            if result is None:
                frozen = {'status': 'pending', 'job_id': job_id,
                          'temporary_zero': True, 'resolution_frozen': True}
                self.counters['pending_at_first_resolve'] += 1
            else:
                frozen = {'status': 'complete', 'job_id': job_id,
                          'prob_has_next': result['prob_has_next'],
                          'resolution_frozen': True}
                self.counters['ready_at_first_resolve'] += 1
            job['frozen'] = frozen
            self.counters['resolved_requests'] += 1
            return dict(frozen)

    def stats(self):
        with self.lock:
            self._check_ready()
            return {'status': 'ready', 'schema': 'lpc.port.predictor_broker.stats.v1',
                    'broker_pid': os.getpid(), 'worker_pid': self.worker_pid,
                    'worker_count': 1, 'process_count': 1,
                    'consumer_count': 2, 'model_count': 2, 'device': self.device,
                    'model_loaded': True, 'normal_input_prewarmed': True,
                    'epoch': self.epoch, 'counters': dict(self.counters),
                    'queued_or_running': self.counters['unique_activated'] - self.counters['completed_predictions'],
                    'staged_not_activated': self.counters['staged_requests'] - self.counters['unique_activated'],
                    'prediction_enqueue_trigger': 'first_prepare_for_extend',
                    'frontend_prediction_submission': 'feature_staging_only',
                    'resolution_policy': 'first_resolve_freezes_ready_or_pending_without_wait',
                    'jobs': len(self.jobs), 'upstream_provenance': self.provenance}

    def reset(self):
        with self.lock:
            self._check_ready()
            unfinished = self.counters['submitted_requests'] - self.counters['completed_predictions']
            if unfinished:
                raise RuntimeError('LPC reset requires an empty predictor queue; outstanding jobs retained')
            self.jobs.clear()
            self.counters = self._zero_counters()
            self.epoch += 1
            return {'status': 'reset', 'epoch': self.epoch}

    def handle(self, message):
        if not isinstance(message, dict):
            raise ValueError('LPC broker needs one JSON object')
        operation = message.get('op')
        allowed = {'submit': {'op', 'request'}, 'activate': {'op', 'job_id'}, 'resolve': {'op', 'job_id'},
                   'ping': {'op'}, 'stats': {'op'}, 'reset': {'op'}}
        if operation not in allowed or set(message) != allowed[operation]:
            raise ValueError('Unsupported LPC broker operation or fields')
        if operation == 'submit':
            return self.submit(message['request'])
        if operation == 'activate':
            return self.activate(message['job_id'])
        if operation == 'resolve':
            return self.resolve(message['job_id'])
        if operation == 'reset':
            return self.reset()
        return self.stats()


class _Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    allow_reuse_address = False


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            line = self.rfile.readline(MAX_LINE + 1)
            if not line or len(line) > MAX_LINE or not line.endswith(b'\n'):
                raise ValueError('LPC broker needs one bounded complete JSON line')
            result = self.server.state.handle(json.loads(line))
        except Exception as exc:
            result = {'status': 'error', 'error': f'{type(exc).__name__}: {exc}'}
        self.wfile.write(json.dumps(result, ensure_ascii=False, separators=(',', ':')).encode() + b'\n')


def _remove_stale_socket(path):
    if not path.exists():
        return
    if not path.is_socket():
        raise RuntimeError('LPC socket path exists and is not a socket')
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(1)
        try:
            probe.connect(str(path))
        except (ConnectionRefusedError, FileNotFoundError):
            path.unlink(missing_ok=True)
        else:
            raise RuntimeError('An LPC predictor broker already owns the requested socket')


class _TaggedOutput:
    def __init__(self, output, consumer_id):
        self.output, self.consumer_id = output, consumer_id

    def put(self, value):
        self.output.put({**value, 'consumer_id': self.consumer_id})


class _PrewarmThenSharedFIFO:
    """Give each unchanged model loop one prewarm, then the same shared FIFO."""
    def __init__(self, shared, prewarm):
        self.shared, self.prewarm = shared, prewarm

    def get(self):
        if self.prewarm is not None:
            value, self.prewarm = self.prewarm, None
            return value
        return self.shared.get()


def run_consumer_process(requests, results, ready, *, device='cuda:0', worker_entry=None):
    """One GPU PID, two normal author loops, one model instance per thread.

    worker_entry is injectable only for CPU transport tests. Production always
    calls the existing run_prediction_worker body without changing batch size,
    feature preprocessing, classifier weights, or inference operations.
    """
    from .predictor_service import prediction_request, run_prediction_worker
    entry = run_prediction_worker if worker_entry is None else worker_entry
    startup_barrier = threading.Barrier(2)
    def consume(index):
        try:
            prewarm = prediction_request(f'__lpc_startup_prewarm__{index}',
                                         f'__lpc_startup_prewarm__{index}', 0,
                                         [{'role': 'user', 'content': 'Hello.'}])
            entry(_PrewarmThenSharedFIFO(requests, prewarm), _TaggedOutput(results, index),
                  ready_queue=_TaggedOutput(ready, index), device=device,
                  startup_barrier=startup_barrier)
        except BaseException as exc:
            startup_barrier.abort()
            error = {'status': 'error', 'error': f'LPC consumer {index}: {type(exc).__name__}: {exc}',
                     'consumer_id': index}
            ready.put(error)
            results.put(error)
    threads = [threading.Thread(target=consume, args=(index,),
                                name=f'lpc_author_predictor_consumer_{index}', daemon=True)
               for index in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--socket', type=Path, required=True)
    parser.add_argument('--status', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--ready-timeout', type=float, default=600)
    args = parser.parse_args()
    if args.device != 'cuda:0':
        raise RuntimeError('LPC uses one author predictor worker on visible GPU0')
    path = args.socket.resolve()
    if len(os.fsencode(path)) >= 104:
        raise RuntimeError('LPC Unix socket path is too long')
    path.parent.mkdir(parents=True, exist_ok=True)
    _remove_stale_socket(path)
    # The public standard path has two consumer threads, each loading its own
    # MLModel and reading one shared FIFO. They share one GPU0 process/context.
    context = multiprocessing.get_context('spawn')
    requests, results, ready = context.Queue(), context.Queue(), context.Queue()
    worker = context.Process(target=run_consumer_process,
                             args=(requests, results, ready), kwargs={'device': args.device},
                             name='lpc_author_predictor_gpu0')
    worker.start()
    stop = threading.Event()
    server = None
    state = None
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupted)
    save(args.status, {'status': 'loading', 'broker_pid': os.getpid(), 'worker_pid': worker.pid,
                       'device': args.device, 'at': now()})
    try:
        deadline = time.monotonic() + args.ready_timeout
        def receive(source):
            while time.monotonic() < deadline:
                if not worker.is_alive():
                    raise RuntimeError(f'LPC author predictor exited before readiness: {worker.exitcode}')
                try:
                    return source.get(timeout=.2)
                except queue.Empty:
                    pass
            raise TimeoutError('LPC model load/normal input prewarm timed out')
        loaded = [receive(ready) for _ in range(2)]
        if any(item.get('status') != 'ready' for item in loaded) or {item.get('consumer_id') for item in loaded} != {0, 1}:
            raise RuntimeError(f'LPC two normal model consumers did not load: {loaded}')
        warmed = [receive(results) for _ in range(2)]
        if (any(item.get('status') != 'complete' or
                item.get('request_id') != f"__lpc_startup_prewarm__{item.get('consumer_id')}" for item in warmed)
                or {item.get('consumer_id') for item in warmed} != {0, 1}):
            raise RuntimeError(f'LPC two normal input prewarms failed: {warmed}')
        state = BrokerState(requests, worker_pid=worker.pid, device=args.device,
                            provenance=[item.get('upstream_provenance') for item in loaded])
        state.mark_ready()
        def collect():
            while not stop.is_set():
                try:
                    response = results.get(timeout=.2)
                    state.complete(response)
                except queue.Empty:
                    if not worker.is_alive():
                        state.fail(f'LPC author worker exited: {worker.exitcode}')
                        return
        collector = threading.Thread(target=collect, daemon=True)
        collector.start()
        server = _Server(str(path), _Handler)
        server.state = state
        save(args.status, {**state.stats(), 'at': now(), 'socket': str(path),
                           'prewarm_request_is_excluded': True})
        print(json.dumps({'event': 'lpc_predictor_ready', **state.stats()}, ensure_ascii=False), flush=True)
        server.serve_forever(poll_interval=.2)
    except BaseException as exc:
        save(args.status, {'status': 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'error',
                           'error': str(exc), 'at': now(), 'broker_pid': os.getpid(), 'worker_pid': worker.pid})
        raise
    finally:
        stop.set()
        if server is not None:
            server.server_close()
        path.unlink(missing_ok=True)
        if worker.is_alive():
            requests.put(None)
            requests.put(None)
            worker.join(timeout=3)
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=5)


if __name__ == '__main__':
    main()
