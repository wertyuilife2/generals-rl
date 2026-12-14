"""Immutable policy bundles; config and weights are opaque to Arena."""
import json
from pathlib import Path
import re
import threading

from generals_arena.util import canonical, digest, file_digest
from .code import load_policy_factory, policy_digest


SCHEMA_VERSION = 1
from generals.protocol.rules import RULES_VERSION as RULES_PROTOCOL


def _object(value, name, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= value.keys() or value.keys() - set(required) - set(optional):
        raise ValueError(f"invalid {name} fields")
    return value


def _integer(value, name, minimum=1, maximum=None):
    if (isinstance(value, bool) or not isinstance(value, int) or value < minimum
            or maximum is not None and value > maximum):
        raise ValueError(f"invalid {name}")
    return value


def _label(value, name, maximum):
    if (not isinstance(value, str) or not value.strip() or len(value.strip()) > maximum
            or any(ord(char) < 32 or ord(char) == 127 for char in value)):
        raise ValueError(f"invalid {name}")
    return value.strip()


def _read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("JSON artifact must contain an object")
    return value


def _json_object(value):
    value = _read_json(value) if isinstance(value, (str, Path)) else value
    if not isinstance(value, dict):
        raise ValueError("JSON artifact must contain an object")
    # Independent trees, deterministic serialization and no nonfinite values.
    return json.loads(canonical(value))


def _sha256(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", value):
        raise ValueError(f"invalid {name} SHA256")
    return value.lower()


def load_manifest(manifest):
    """Validate a manifest without reading config or importing policy code."""
    value = _json_object(manifest)
    _object(value, "policy manifest", ("schema_version", "name", "rules", "artifacts", "capabilities", "entrypoint"))
    if type(value["schema_version"]) is not int or value["schema_version"] != SCHEMA_VERSION:
        raise ValueError("unsupported policy manifest schema_version")
    if value["rules"] != RULES_PROTOCOL:
        raise ValueError("unsupported rules protocol")
    if not isinstance(value["entrypoint"], str) or not re.fullmatch(
            r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", value["entrypoint"]):
        raise ValueError("policy entrypoint must be module:callable")
    value["name"] = _label(value["name"], "name", 128)
    artifacts = _object(value["artifacts"], "artifacts", ("weights", "config", "code"))
    paths = []
    for role, artifact in artifacts.items():
        _object(artifact, f"{role} artifact", ("path", "sha256"))
        path = artifact["path"]
        if (not isinstance(path, str) or not path or Path(path).is_absolute()
                or any(part in (".", "..") for part in path.split("/")) or "\\" in path):
            raise ValueError("artifact path must be a normalized relative path")
        paths.append(path)
        artifact["sha256"] = _sha256(artifact["sha256"], role)
    if len(set(paths)) != 3 or "manifest.json" in paths:
        raise ValueError("artifact paths must be distinct and exclude manifest.json")
    if any(Path(left) in Path(right).parents for left in paths for right in paths if left != right):
        raise ValueError("artifact paths must not overlap")
    capabilities = _object(value["capabilities"], "capabilities", ("maps", "player_counts"))
    counts = capabilities["player_counts"]
    if not isinstance(counts, list) or not counts:
        raise ValueError("player_counts must be a nonempty list")
    for count in counts:
        _integer(count, "player_counts entry", 2, 8)
    if len(set(counts)) != len(counts):
        raise ValueError("duplicate player_counts")
    capabilities["player_counts"] = sorted(counts)
    maps = capabilities["maps"]
    if isinstance(maps, dict) and set(maps) == {"shapes"}:
        shapes = maps["shapes"]
        if not isinstance(shapes, list) or not shapes:
            raise ValueError("maps.shapes must be a nonempty list of [width, height]")
        for shape in shapes:
            if not isinstance(shape, list) or len(shape) != 2:
                raise ValueError("map shape must be [width, height]")
            for side in shape:
                _integer(side, "map side")
        if len({tuple(shape) for shape in shapes}) != len(shapes):
            raise ValueError("duplicate map shapes")
        maps["shapes"] = sorted(shapes)
    else:
        _object(maps, "map range", ("width", "height"))
        for axis in ("width", "height"):
            bounds = maps[axis]
            if not isinstance(bounds, list) or len(bounds) != 2:
                raise ValueError(f"maps.{axis} must be [minimum, maximum]")
            _integer(bounds[0], f"maps.{axis} minimum")
            _integer(bounds[1], f"maps.{axis} maximum", bounds[0])
    return value


def capabilities_supports(capabilities, width, height, players):
    """Whether one map/player combination is in validated v1 capabilities.

    All declared shapes/ranges apply to every declared player count. A future
    implementation must validate that whole product before accepting a policy.
    """
    if any(type(value) is not int or value < 1 for value in (width, height, players)):
        return False
    if players not in capabilities["player_counts"]:
        return False
    maps = capabilities["maps"]
    return ([width, height] in maps["shapes"] if "shapes" in maps else
            maps["width"][0] <= width <= maps["width"][1]
            and maps["height"][0] <= height <= maps["height"][1])


def validate_bundle(bundle):
    """Validate a complete package without importing its code or parsing config."""
    root = Path(bundle)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("bundle must be a local directory")
    manifest_path = root / "manifest.json"
    if manifest_path.is_symlink():
        raise ValueError("bundle artifacts cannot contain symlinks")
    manifest = load_manifest(manifest_path)
    paths = {}
    for role, artifact in manifest["artifacts"].items():
        path = root / artifact["path"]
        if any(candidate.is_symlink() for candidate in (path, *path.parents) if candidate != root.parent):
            raise ValueError("bundle artifacts cannot contain symlinks")
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("artifact escapes bundle directory")
        actual = policy_digest(path) if role == "code" else file_digest(path)
        if actual != artifact["sha256"]:
            raise ValueError(f"{role} SHA256 mismatch")
        paths[role] = str(path.resolve())
    return {"policy_id": digest({"kind": "package", "manifest": manifest}),
            "name": manifest["name"], "manifest": manifest, "paths": paths}


def resolve_bundle(directory, policy_id, *, device='cpu'):
    from generals_arena.competitions.store import CompetitionStore
    return _resolve_policy(directory, policy_id, device=device,
                           entries=CompetitionStore(directory).entrants())


def snapshot_bundle(directory, bundle, *, device='cpu'):
    """Validate the installed package in place. The league stores its identity."""
    if not isinstance(device, str) or not re.fullmatch(r'cpu|cuda(?::\d+)?', device):
        raise ValueError('policy device must be cpu or cuda[:index]')
    info = validate_bundle(bundle)
    return {'name': info['name'], 'kind': 'package', 'version': info['policy_id'],
            'bundle': str(Path(bundle).resolve()), 'device': device}


def create_controller(*, bundle, device='cpu', player_id=0, seed=0):
    """Construct an opaque policy package through its verified entrypoint."""
    info = validate_bundle(bundle)
    manifest = info['manifest']
    factory = load_policy_factory(info['paths']['code'], manifest['entrypoint'],
                                  manifest['artifacts']['code']['sha256'])
    return factory(weights=info['paths']['weights'], config_path=info['paths']['config'],
                   device=device, player_id=player_id, seed=seed)


def _registered_execution(spec, entries):
    entry = next((entry for entry in (entries or {}).values()
                  if entry['kind'] == spec['kind'] and entry['name'] == spec['name']), None)
    return {**spec, 'execution': entry.get('execution', {})} if entry else spec


def _resolve_policy(directory, version, *, device=None, entries=None):
    if not re.fullmatch('[a-f0-9]{64}', version):
        raise ValueError('policy/ requires a full version hash from a run or commit report')
    entry = next((e for e in (entries or {}).values() if e['version'] == version), None)
    if entry is None:
        raise ValueError('policy version is not registered; supply its source path')
    return select_policy(directory, '@' + entry['name'], device=device, entries=entries)


_build_lock = threading.Lock()


def native_source(source, parameters=None, *, filename=None):
    from .native import source_identity
    source = Path(source).resolve()
    version, metadata, files = source_identity(source, parameters)
    if filename and filename != source.name:
        if not source.is_file() or Path(filename).name != filename:
            raise ValueError('expected a logical source filename')
        files[filename] = files.pop(source.name)
        metadata['sources'][filename] = metadata['sources'].pop(source.name)
        version = digest(metadata)
    descriptor = {'path': str(source), 'parameters': metadata['parameters']}
    if filename:
        descriptor['filename'] = filename
    return descriptor, (version, metadata, files)


def compile_source(descriptor, expected=None):
    from .native import build_bundle, _private_cache
    source = descriptor['path']
    _, snapshot = native_source(source, descriptor.get('parameters'), filename=descriptor.get('filename'))
    version = snapshot[0]
    if expected and version != expected:
        raise ValueError(f'installed source changed for {source}')
    with _build_lock:
        target = _private_cache() / (version + '.zip')
        if not target.is_file():
            build_bundle(source, target, snapshot=snapshot)
    return str(target)


def snapshot_policy(directory, source, parameters=None):
    descriptor, (version, _, _) = native_source(source, parameters)
    path = Path(source)
    name = path.parent.name if path.name == 'policy.cpp' else path.stem
    return {'name': name, 'kind': 'cpp', 'version': version,
            'source': descriptor, 'bundle': descriptor['path']}


def snapshot_policy_spec(entry):
    return {'name': entry['name'], 'kind': 'cpp',
            'source': entry['source'], 'bundle': entry['source']['path']}


def select_policy(directory, value, parameters=None, device=None, entries=None):
    """Resolve one public selector without accessing a database or competition."""
    from .builtin import wait_spec
    from .entries import verify_artifacts
    value, entries = str(value), entries or {}
    if value.startswith('baseline/'):
        kind = value[len('baseline/'):]
        from generals_baselines import AI_KINDS, ANONYMOUS_KINDS, anonymous_execution, anonymous_source
        if any(e['name'] == kind and e.get('category') == 'baseline'
               and e['kind'] in ('cpp', 'package') for e in entries.values()):
            try:
                spec = select_policy(directory, '@' + kind, parameters, device, entries)
                target = spec['source']['path'] if 'source' in spec else spec.get('bundle')
                if not target or Path(target).exists():
                    return {**spec, 'name': kind, 'category': 'baseline'}
            except ValueError:
                if kind not in ANONYMOUS_KINDS:
                    raise
        if kind in ANONYMOUS_KINDS:
            source = anonymous_source(kind)
            spec = select_policy(directory, source, parameters, device, entries)
            execution = anonymous_execution(kind)
            if execution:
                spec['execution'] = execution
            return {**spec, 'name': kind, 'category': 'baseline'}
        if kind == 'wait':
            return wait_spec()
        if kind not in AI_KINDS:
            raise ValueError(f'unknown baseline; choose from {", ".join((*AI_KINDS, *ANONYMOUS_KINDS, "wait"))}')
        return {'name': 'random' if kind == 'random' else f'baseline/{kind}',
                'kind': 'baseline', 'policy': kind}
    if value.startswith('policy/'):
        return _resolve_policy(directory, value[len('policy/'):], device=device, entries=entries)
    if value.startswith('@'):
        entry = next((entry for entry in entries.values() if entry['name'] == value[1:]), None)
        if entry is None:
            raise ValueError('@name must identify a registered native or packaged policy')
        # This historical entry only describes results for the retired
        # Human.exe package. Its C++ candidate is not a drop-in replacement.
        if (entry['name'] == 'anonymous-v2' and entry.get('category') == 'baseline'
                and entry['kind'] == 'package'):
            raise ValueError('anonymous-v2 is a historical baseline with no active implementation')
        if entry['name'] == 'WAIT' and entry['kind'] == 'custom' and entry['factory'] == wait_spec()['factory']:
            verify_artifacts(entry)
            return {**wait_spec(), 'execution': entry.get('execution', {})}
        if entry['kind'] == 'baseline':
            return {'name': entry['name'], 'kind': 'baseline', 'policy': entry['factory_kwargs']['kind'],
                    'execution': entry.get('execution', {})}
        if entry['kind'] not in ('cpp', 'package'):
            raise ValueError('@name must identify a registered native or packaged policy')
        if 'source' in entry:
            return {**snapshot_policy_spec(entry), 'execution': entry.get('execution', {})}
        verify_artifacts(entry)
        if entry['kind'] == 'package':
            return {'name': entry['name'], 'kind': 'package', 'bundle': entry['factory_kwargs']['bundle'],
                    'device': device or entry['factory_kwargs']['device'], 'execution': entry.get('execution', {})}
        return {'name': f'cpp-{entry["version"][:16]}', 'kind': 'cpp',
                'version': entry['version'], 'bundle': entry['artifact_paths']['bundle'], 'execution': entry.get('execution', {})}
    if (Path(value) / 'manifest.json').is_file():
        if parameters is not None:
            raise ValueError('--params applies to native policies')
        spec = snapshot_bundle(directory, value, device=device or 'cpu')
        return _registered_execution(spec, entries)
    return _registered_execution(snapshot_policy(directory, value, parameters), entries)
