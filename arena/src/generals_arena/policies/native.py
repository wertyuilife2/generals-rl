"""Arena-owned C++ policy build, immutable artifacts and direct timed C ABI.

This is a policy host, not a game backend. Native code is trusted local code;
the match process contains crashes/hangs but is not an OS security sandbox.
"""
from functools import lru_cache
from dataclasses import dataclass
from contextlib import contextmanager
from hashlib import sha256
import io
import fcntl
import ctypes as C
import json
import os
from pathlib import Path, PurePosixPath
from generals.protocol.native import INCLUDE as PROTOCOL_INCLUDE
import platform
import re
import shutil
import stat
import subprocess
import tempfile
import threading
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np
from generals import Action
from generals_arena.util import canonical, digest, file_digest

SDK = Path(__file__).with_name('sdk')
ARENA_POLICY_HEADER = PROTOCOL_INCLUDE / 'arena_policy.h'
DECISION_NS = 10_000_000
PROTOCOL = 'arena-cpp-library-v2'


class PolicyError(RuntimeError):
    def __init__(self, message, *, details=None):
        super().__init__(message)
        self.details = details or {}


def decision_timeout(details):
    return details.get('kind') == 'timeout' and details.get('phase') == 'decision'


# Coordinators own the lifetime of extracted policies, including those used
# in children that a decision watchdog may terminate without running cleanup.
_runtime_scratch = None
_cache_root = None
_cache_lock = threading.Lock()


def _private_cache():
    global _runtime_scratch, _cache_root
    if _cache_root is None:
        with _cache_lock:
            if _cache_root is None:
                _runtime_scratch = tempfile.TemporaryDirectory(prefix='generals-arena-runtime-')
                _cache_root = Path(_runtime_scratch.name)
    return _cache_root


def use_worker_cache(directory):
    global _cache_root
    _cache_root = Path(directory)


def source_identity(directory, parameters=None):
    supplied = Path(directory)
    if supplied.is_symlink():
        raise ValueError('policy sources cannot contain symlinks')
    directory = supplied.resolve()
    if not directory.exists():
        raise ValueError(f'policy source does not exist: {supplied}')
    files = {}
    if directory.is_file():
        if directory.suffix != '.cpp':
            raise ValueError('policy source must be a .cpp file or a directory')
        root = directory.parent
        pending = [directory]
    else:
        root = directory
        pending = sorted(directory.rglob('*'))
    seen = set()
    while pending:
        path = pending.pop(0)
        if path.is_symlink():
            raise ValueError('policy sources cannot contain symlinks')
        if path in seen:
            continue
        seen.add(path)
        if path.is_file() and path.suffix in ('.cpp', '.h', '.hpp'):
            name = path.relative_to(root).as_posix()
            if path.name == 'arena_policy.h':
                if path.read_bytes() != ARENA_POLICY_HEADER.read_bytes():
                    raise ValueError('arena_policy.h must match the Arena SDK')
                continue
            files[name] = path.read_bytes()
            if directory.is_file():
                for include in re.findall(rb'^\s*#\s*include\s*"([^"\r\n]+)"', files[name], re.M):
                    include = include.decode()
                    local = path.parent/include
                    if not local.exists():
                        local = root/include
                    if include == 'arena_policy.h' and not local.exists():
                        continue  # Supplied by Arena, even without a workspace header.
                    if local.is_symlink() or not local.resolve().is_relative_to(root):
                        raise ValueError('local policy includes must stay inside the source directory')
                    if not local.is_file() or local.suffix not in ('.h', '.hpp'):
                        raise ValueError(f'local include must be a .h/.hpp file: {include}')
                    pending.append(local.resolve())
    if not any(name.endswith('.cpp') for name in files):
        raise ValueError('source directory must contain a .cpp file')
    if sum(map(len, files.values())) > 20*1024*1024:
        raise ValueError('policy sources exceed 20 MiB')
    compiler = shutil.which(os.environ.get('CXX', 'c++'))
    if not compiler:
        raise RuntimeError('a C++17 compiler is required (CXX)')
    version = subprocess.check_output([compiler, '--version'], text=True, timeout=15).splitlines()[0]
    parameters = {} if parameters is None else parameters
    if not isinstance(parameters, dict):
        raise ValueError('policy parameters must be a JSON object')
    flags = ['-std=c++17', '-O3', '-ffp-contract=off', '-fPIC', '-fvisibility=hidden',
             '-dynamiclib' if platform.system() == 'Darwin' else '-shared']
    identity = {'protocol': PROTOCOL, 'platform': [platform.system(), platform.machine()],
                'compiler': version, 'compiler_path': compiler, 'flags': flags,
                'sources': {name: sha256(data).hexdigest() for name, data in files.items()},
                'sdk': {name: file_digest((SDK if name == 'adapter.cpp' else PROTOCOL_INCLUDE)/name) for name in ('arena_policy.h', 'adapter.cpp', 'decision.h')},
                'parameters': parameters, 'decision_limit_ns': DECISION_NS}
    # Validate parameters before creating any registered artifact.
    return digest(identity), identity, files


def build_bundle(directory, destination, parameters=None, *, snapshot=None):
    """Snapshot first, compile only the snapshot, then atomically publish a zip."""
    key, metadata, files = source_identity(directory, parameters) if snapshot is None else snapshot
    with tempfile.TemporaryDirectory(dir=_private_cache()) as scratch:
        root = Path(scratch)
        source = root/'source'
        source.mkdir()
        for name, contents in files.items():
            target = source/name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(contents)
        for name in ('arena_policy.h', 'adapter.cpp', 'decision.h'):
            (root/name).write_bytes(((SDK if name == 'adapter.cpp' else PROTOCOL_INCLUDE)/name).read_bytes())
        result = subprocess.run([metadata['compiler_path'], *metadata['flags'], '-I', str(root),
            '-I', str(PROTOCOL_INCLUDE), '-I', str(source), str(root/'adapter.cpp'),
            *(str(source/name) for name in files if name.endswith('.cpp')),
            '-o', str(root/'policy.so')], capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise ValueError(f'C++ policy compilation failed:\n{result.stderr}')
        metadata = {**metadata, 'version': key, 'library_sha256': file_digest(root/'policy.so')}
        data = {'manifest.json': canonical(metadata).encode(),
                'params.json': canonical(metadata['parameters']).encode(),
                'policy.so': (root/'policy.so').read_bytes(),
                'sdk/arena_policy.h': (root/'arena_policy.h').read_bytes(),
                'sdk/adapter.cpp': (root/'adapter.cpp').read_bytes(),
                'sdk/decision.h': (root/'decision.h').read_bytes(),
                **{'source/'+name: content for name, content in files.items()}}
        output = io.BytesIO()
        with ZipFile(output, 'w', compression=ZIP_DEFLATED) as archive:
            for name, content in sorted(data.items()):
                info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = ZIP_DEFLATED
                archive.writestr(info, content)
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as stream:
            stream.write(output.getvalue())
    return metadata


def bundle_info(bundle):
    with ZipFile(bundle) as archive:
        return _bundle_metadata(archive)


def _bundle_metadata(archive):
    metadata = json.loads(archive.read('manifest.json'))
    if metadata.get('protocol') != PROTOCOL or metadata.get('decision_limit_ns') != DECISION_NS:
        raise ValueError('unsupported C++ policy protocol or decision limit')
    if metadata['platform'] != [platform.system(), platform.machine()]:
        raise ValueError('policy binary is for another platform; register its source here')
    return metadata


def _unpack(bundle, expected=None):
    # The OS may purge its temporary directory while a long-running Arena
    # process is still alive.  Re-check the extracted artifact on every new
    # controller instead of caching a Path that may no longer exist.
    # Hash, inspect and extract the same snapshot, reading the bundle once.
    payload = Path(bundle).read_bytes()
    actual = sha256(payload).hexdigest()
    if expected is not None and actual != expected:
        raise ValueError('policy bundle changed')
    expected = actual
    with ZipFile(io.BytesIO(payload)) as archive:
        metadata = _bundle_metadata(archive)
    parent = _private_cache()
    target = parent/expected

    def valid():
        try:
            return (target.is_dir() and not target.is_symlink()
                    and file_digest(target/'policy.so') == metadata['library_sha256']
                    and (target/'params.json').read_text() == canonical(metadata['parameters']))
        except (FileNotFoundError, NotADirectoryError):
            return False

    # Cache eviction can leave an empty directory behind. Serialize validation
    # and replacement so several match workers never consume a partial repair.
    with (parent/f'.{expected}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if valid():
            return target
        if target.is_symlink() or target.is_file():
            target.unlink()
        elif target.exists():
            shutil.rmtree(target)
        with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
            root = Path(temporary)/'artifact'
            root.mkdir(mode=0o700)
            with ZipFile(io.BytesIO(payload)) as archive:
                names = archive.namelist()
                if len(names) != len(set(names)) or sum(i.file_size for i in archive.infolist()) > 100*1024*1024:
                    raise ValueError('invalid or oversized policy bundle')
                for info in archive.infolist():
                    path = PurePosixPath(info.filename)
                    if path.is_absolute() or '..' in path.parts or stat.S_ISLNK(info.external_attr >> 16):
                        raise ValueError('unsafe policy artifact path')
                    item = root/path
                    item.parent.mkdir(parents=True, exist_ok=True)
                    item.write_bytes(archive.read(info))
            if file_digest(root/'policy.so') != metadata['library_sha256']:
                raise ValueError('policy executable checksum mismatch')
            if (root/'params.json').read_text() != canonical(metadata['parameters']):
                raise ValueError('policy parameter checksum mismatch')
            (root/'policy.so').chmod(0o500)
            try:
                root.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
        if not valid():
            raise ValueError('cached policy artifact changed')
    return target



# Set only inside Arena's single match process. No policy runs in the web server.
DIAGNOSTICS = None
METRIC_FIELDS = ('calls', 'total_ns', 'max_ns', 'max_tick', 'timeouts', 'errors', 'last_ns', 'status')


@lru_cache(maxsize=128)
def _library(path):
    lib = C.CDLL(str(path))
    metric = C.POINTER(C.c_int64)
    lib.arena_host_create.argtypes = [C.c_int, C.c_uint64, C.c_char_p, metric]
    lib.arena_host_create.restype = C.c_void_p
    lib.arena_host_act.argtypes = [C.c_void_p, C.c_void_p, metric]
    lib.arena_host_act.restype = C.c_int64
    lib.arena_host_destroy.argtypes = [C.c_void_p, metric]
    lib.arena_host_destroy.restype = None
    return lib


def _runtime_library(root):
    """Old submissions rebuild their SDK adapter automatically for the native loop."""
    original = root/'policy.so'
    if hasattr(_library(original), 'arena_host_decide'):
        return original
    # This key only avoids repeated compilation; it never rejects a submission.
    adapter = SDK/'adapter.cpp'
    key = digest({name: file_digest(path) for name, path in (
        ('adapter', adapter), ('header', ARENA_POLICY_HEADER),
        ('decision', PROTOCOL_INCLUDE/'decision.h'))})
    target = root/f'runtime-{key}.so'
    with (root/'.runtime-build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.is_file():
            metadata = json.loads((root/'manifest.json').read_text())
            compiler = shutil.which(os.environ.get('CXX', 'c++'))
            if not compiler:
                raise RuntimeError('a C++17 compiler is required (CXX)')
            with tempfile.TemporaryDirectory(dir=root) as temporary:
                output = Path(temporary)/'policy.so'
                result = subprocess.run([compiler, *metadata['flags'], '-I', str(SDK),
                    '-I', str(PROTOCOL_INCLUDE), '-I', str(root/'source'), str(adapter),
                    *(str(root/'source'/name) for name in metadata['sources'] if name.endswith('.cpp')),
                    '-o', str(output)], capture_output=True, text=True, timeout=120)
                if result.returncode:
                    raise ValueError(f'C++ policy compilation failed:\n{result.stderr}')
                output.replace(target)
    return target


@lru_cache(maxsize=1)
def _host():
    from generals.backends._build import build_extension
    from generals.protocol.native import INCLUDE
    return build_extension(Path(__file__).with_name('host.cpp'), name='_generals_arena_host',
                           include_dirs=[INCLUDE])[0]


@lru_cache(maxsize=1)
def _bound_library():
    return C.CDLL(_host().__file__)


class _BoundPolicy(C.Structure):
    _fields_ = [(name, C.c_void_p) for name in
                ('handles', 'call', 'previous', 'metrics', 'headers', 'cursor')]


def metrics(values):
    data = {name: int(values[i]) for i, name in enumerate(METRIC_FIELDS)}
    return {key: data[key] for key in METRIC_FIELDS[:6]} | {
        'limit_ns': DECISION_NS, 'native_max_ns': data['max_ns'],
        'measurement': 'serial native policy decision wall time; excludes observations and IPC'}


@dataclass(frozen=True)
class NativeResources:
    """Verified code and immutable parameters, shared without user instances."""
    bundle: str
    bundle_sha256: str
    root: Path
    library_path: Path
    library: object
    params: bytes


def load_resources(bundle, expected_sha256=None):
    bundle = str(Path(bundle).resolve())
    root = _unpack(bundle, expected_sha256)
    library_path = _runtime_library(root)
    return NativeResources(bundle, root.name, root, library_path,
                           _library(library_path), (root/'params.json').read_bytes())


class NativeController:
    """Direct C ABI call. All policies and the env CPU engine share one match process."""
    batch_device = 'cpu'
    requires_isolation = True
    def __init__(self, *, bundle, player_id=0, seed=0, expected_sha256=None, _source=None, _resources=None):
        self._resources = (_source._resources if _source is not None else
                           _resources if _resources is not None else load_resources(bundle, expected_sha256))
        resource = self._resources
        self.bundle, self.bundle_sha256, self.root = resource.bundle, resource.bundle_sha256, resource.root
        self._library_path, self._params = resource.library_path, resource.params
        self.lib, self.instance = None, None
        self.previous, self.player_id = None, player_id
        self.values = np.zeros(8, dtype=np.int64)
        self._children = []

    def _activate(self, stage, tick=0):
        if DIAGNOSTICS is not None:
            if hasattr(self, '_batch_lane'):
                DIAGNOSTICS.select(self._batch_lane)
            DIAGNOSTICS.header[1:4] = [self.player_id, tick, stage]

    def _idle(self):
        if DIAGNOSTICS is not None:
            DIAGNOSTICS.header[1] = -1

    def _check(self, tick, phase):
        status = int(self.values[7])
        if status:
            details = {'kind': 'timeout' if status == 1 else 'policy_error', 'player': self.player_id,
                       'tick': int(tick), 'elapsed_ns': int(self.values[6]),
                       'limit_ns': DECISION_NS if phase == 'decision' else 2_000_000_000,
                       'bundle_sha256': self.bundle_sha256, 'phase': phase}
            if hasattr(self, '_batch_lane'):
                details['lane'] = self._batch_lane
            raise PolicyError(f'C++ policy {phase} {details["kind"]}: '
                              f'{details["elapsed_ns"]/1e6:.3f} ms', details=details)

    def reset(self, player_id, seed):
        self.close()
        self.player_id, self.previous = int(player_id), None
        if DIAGNOSTICS is not None and hasattr(self, '_batch_lane'):
            DIAGNOSTICS.select(self._batch_lane)
        self.values = (DIAGNOSTICS.records[self.player_id] if DIAGNOSTICS is not None
                       else np.zeros(8, dtype=np.int64))
        self.values[:] = 0
        self._activate(1)
        self.lib = self._resources.library
        self._native_act = _host().act
        self._act_address = C.cast(self.lib.arena_host_act, C.c_void_p).value
        self.instance = self.lib.arena_host_create(self.player_id, int(seed),
            self._params, self.values.ctypes.data_as(C.POINTER(C.c_int64)))
        self._idle()
        self._check(0, 'initialization')

    @property
    def decision_metrics(self):
        return metrics(self.values)

    def act(self, obs):
        if self.instance is None:
            raise RuntimeError('policy must be reset before acting')
        self._activate(2, obs.tick)
        try:
            encoded = self._native_act(self.instance, self._act_address, obs, self.previous, self.values)
        finally:
            self._idle()
        self._check(obs.tick, 'decision')
        if not 0 <= encoded <= obs.size*8:
            self.values[5] += 1
            raise PolicyError('C++ policy returned an invalid action encoding', details={
                'kind': 'policy_error', 'player': self.player_id, 'tick': obs.tick,
                'elapsed_ns': int(self.values[6]), 'limit_ns': DECISION_NS, 'phase': 'decision'})
        return Action.decode(encoded)

    def on_result(self, move):
        self.previous = [move.player_id, move.action.encode(), int(move.valid), move.source,
            move.target, move.moved, int(move.captured), -1 if move.eliminated is None else move.eliminated,
            int(move.target_owned)]

    def reset_batch(self, player_ids, seeds):
        self.close()
        if not len(player_ids) or len(player_ids) != len(seeds):
            raise ValueError('one player id and seed are required per lane')
        self._seats = np.asarray(player_ids, dtype=np.int64)
        self._previous = np.zeros((len(seeds), 10), dtype=np.int64)
        self._actions = np.zeros(len(seeds), dtype=np.int64)
        try:
            for lane, (seat, seed) in enumerate(zip(player_ids, seeds, strict=True)):
                child = NativeController(bundle=self.bundle, _source=self)
                child._batch_lane = lane
                self._children.append(child)
                child.reset(int(seat), int(seed))
            self._handles = np.asarray([c.instance for c in self._children], dtype=np.uintp)
            self._metrics = np.asarray([c.values.ctypes.data for c in self._children], dtype=np.uintp)
            self._headers = np.asarray([DIAGNOSTICS.journals[i].header.ctypes.data
                                       for i in range(len(seeds))], dtype=np.uintp) if DIAGNOSTICS is not None else np.zeros(len(seeds), np.uintp)
            self._active_lane = DIAGNOSTICS.active_lane if DIAGNOSTICS is not None else np.full(1, -1, np.int64)
        except BaseException:
            self.close()
            raise

    def act_batch(self, raw):
        if not self._children:
            raise RuntimeError('reset_batch must be called before act_batch')
        if not np.array_equal(raw['player_ids'], self._seats):
            raise ValueError('observation player_ids differ from reset_batch')
        failed = _host().act_batch(self._handles, self._children[0]._act_address, raw,
            self._previous, self._metrics, self._actions, self._headers, self._active_lane)
        if failed >= 0:
            try:
                self._children[failed]._check(int(raw['state']['tick'][failed]), 'decision')
            except PolicyError as exc:
                exc.details['lane'] = failed
                raise
        return self._actions

    def on_result_batch(self, raw):
        active, rows = raw['active'], raw['moves']
        self._previous[active, 0] = 1
        self._previous[active, 1] = self._seats[active]
        self._previous[active, 2] = raw['actions'][active]
        self._previous[active, 3:] = rows[active, 1:8]
        # ArenaMoveResult's source is canonical -1 for WAIT.
        self._previous[active, 4] = np.where(raw['actions'][active] > 0,
                                            (raw['actions'][active] - 1) // 8, -1)

    @contextmanager
    def native_batch(self, height, width, players):
        from generals.protocol.native import ABI_VERSION, PolicyABI, PolicyBinding, address
        if not self._children or np.any(self._seats < 0) or np.any(self._seats >= players):
            raise ValueError('reset_batch with valid player ids before binding')
        self._previous[:, 1] = self._seats
        context = _BoundPolicy(self._handles.ctypes.data, address(self._children[0].lib.arena_host_decide),
            self._previous.ctypes.data, self._metrics.ctypes.data, self._headers.ctypes.data,
            self._active_lane.ctypes.data)
        library = _bound_library()
        abi = PolicyABI(ABI_VERSION, C.addressof(context), address(library.arena_bound_act),
                        address(library.arena_bound_feedback), address(library.arena_bound_one))
        def check_error(lane, tick):
            self._children[lane]._check(tick, 'decision')
        yield PolicyBinding(abi, (self, context, library), check_error)

    def close(self):
        children, self._children = self._children, []
        for child in children:
            child.close()
        if self.instance is not None:
            instance, self.instance = self.instance, None
            tick = int(DIAGNOSTICS.header[0]) if DIAGNOSTICS is not None else 0
            self._activate(3, tick)
            self.lib.arena_host_destroy(instance, self.values.ctypes.data_as(C.POINTER(C.c_int64)))
            self._idle()
            self._check(tick, 'destruction')

    def release_batch(self):
        # Retain verified code/parameters, but run user destructors while this
        # match's journal is still bound. No user instance crosses a game boundary.
        self.close()
        self.values = np.zeros(8, dtype=np.int64)
        for name in ('_handles', '_metrics', '_headers', '_active_lane'):
            self.__dict__.pop(name, None)


def create_controller(*, bundle, player_id, seed, expected_sha256=None, _resources=None):
    return NativeController(bundle=bundle, player_id=player_id, seed=seed,
                            expected_sha256=expected_sha256, _resources=_resources)
