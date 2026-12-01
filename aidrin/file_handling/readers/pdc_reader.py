"""Proactive Data Containers (PDC) reader.

PDC (https://github.com/hpc-io/pdc) is a high-performance, object-centric data
management framework for moving data across memory and storage systems. Its data
lives in objects on a running PDC server, not in files, so AIDRIN reads it
through a small JSON *descriptor* file with the ``.pdc`` extension that names
the objects to load::

    {
        "objects": ["age", "income", "score"],
        "container": "census",
        "pdc_tmpdir": "/path/to/pdc_tmp"
    }

``objects`` is required: the PDC client API cannot list the objects a server
holds, only the ones the current process opened. ``container`` is optional and
only checked for existence. ``pdc_tmpdir`` is optional and points at the
directory holding the server's ``server.cfg`` (the same ``PDC_TMPDIR`` the
server was started with); a relative path is resolved against the descriptor's
directory. When omitted, the ``PDC_TMPDIR`` environment variable is used, and
when that is unset too, PDC's own default ``./pdc_tmp``.

Objects are read with PDCpy (https://github.com/hpc-io/PDCpy), PDC's official
Python interface, which has to be built against the same PDC installation the
server runs.

Objects map to DataFrame columns with the same rules as the Zarr reader: one
object of up to 2 dimensions, or several 1D objects of equal length. Objects of
3 or more dimensions are refused rather than flattened. ``selected_keys`` picks
which of the descriptor's objects and views to read.

``views`` (optional) adds columns that the PDC server derives from other
objects with PDC's region analysis API, so the client never reads the inputs
to compute them. The one view so far is the magnitude of a vector stored as
one object per component::

    "views": {"speed": {"magnitude": ["vx", "vy", "vz"]}}

The components must be FLOAT or DOUBLE objects of the same shape, and must
already be on the server's storage (written in an earlier server session, or
flushed): PDC computes the view from storage, and over data still only in the
server's cache it returns garbage. The server keeps each computed view in an
object named after its components (see ``view_object_name``), so later reads
of the same view, from any process, are plain reads. Views need PDCpy and PDC
builds with region analysis support.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import socket
import threading
from typing import Any

import numpy as np
import pandas as pd

from aidrin.file_handling.readers.structured import (
    INVENTORY_EMPTY,
    INVENTORY_LEGACY,
    INVENTORY_MULTI,
    INVENTORY_SINGLE,
    DatasetEntry,
    InventoryResult,
    StructuredFileReader,
    make_inventory,
)


_log = logging.getLogger(__name__)

# The PDC client falls back to this when PDC_TMPDIR is unset (pdc_client_connect.c).
DEFAULT_PDC_TMPDIR = "pdc_tmp"


class PDCError(RuntimeError):
    """A PDC descriptor, connection, or object read failed."""


def _require_pdcpy():
    try:
        import pdc
    except ImportError as exc:
        raise ImportError(
            "PDC support requires PDCpy (https://github.com/hpc-io/PDCpy), built against your PDC "
            "installation: set PDC_DIR and MERCURY_DIR, put PDC's lib directory on LD_LIBRARY_PATH, "
            "then run: pip install PDCpy"
        ) from exc
    return pdc


def load_descriptor(path: str) -> dict[str, Any]:
    """Parse and validate a ``.pdc`` descriptor file."""
    try:
        with open(path, encoding="utf-8") as fh:
            spec = json.load(fh)
    except json.JSONDecodeError as exc:
        raise PDCError(f"PDC descriptor '{path}' is not valid JSON: {exc}") from exc
    if not isinstance(spec, dict):
        raise PDCError(f"PDC descriptor '{path}' must be a JSON object.")

    views = _load_views(path, spec.get("views"))

    objects = spec.get("objects", [] if views else None)
    if (
        not isinstance(objects, list)
        or not (objects or views)
        or not all(isinstance(o, str) and o for o in objects)
    ):
        raise PDCError(
            f"PDC descriptor '{path}' needs \"objects\": a non-empty list of object names "
            "(it may be empty or omitted when \"views\" is given)."
        )
    if len(set(objects)) != len(objects):
        raise PDCError(f"PDC descriptor '{path}' lists an object more than once.")
    clashes = sorted(set(objects) & set(views))
    if clashes:
        raise PDCError(f"PDC descriptor '{path}': {', '.join(clashes)} is both an object and a view.")

    container = spec.get("container")
    if container is not None and (not isinstance(container, str) or not container):
        raise PDCError(f"PDC descriptor '{path}': \"container\" must be a non-empty string.")

    tmpdir = spec.get("pdc_tmpdir")
    if tmpdir is not None:
        if not isinstance(tmpdir, str) or not tmpdir:
            raise PDCError(f"PDC descriptor '{path}': \"pdc_tmpdir\" must be a non-empty string.")
        if not os.path.isabs(tmpdir):
            tmpdir = os.path.join(os.path.dirname(os.path.abspath(path)), tmpdir)
        tmpdir = os.path.normpath(tmpdir)

    return {"objects": list(objects), "views": views, "container": container, "pdc_tmpdir": tmpdir}


VIEW_OPERATIONS = ("magnitude",)


def _load_views(path: str, views) -> dict[str, list[str]]:
    """Validate ``"views"``; returns ``{view name: component object names}``."""
    if views is None:
        return {}
    if not isinstance(views, dict) or not views:
        raise PDCError(f"PDC descriptor '{path}': \"views\" must be a non-empty object of view definitions.")
    parsed = {}
    for name, definition in views.items():
        if not name:
            raise PDCError(f"PDC descriptor '{path}': view names must be non-empty.")
        if not isinstance(definition, dict) or list(definition) != ["magnitude"]:
            raise PDCError(
                f"PDC descriptor '{path}': view '{name}' must be {{\"magnitude\": [component, ...]}} "
                f"(supported operations: {', '.join(VIEW_OPERATIONS)})."
            )
        components = definition["magnitude"]
        if (
            not isinstance(components, list)
            or not components
            or not all(isinstance(c, str) and c for c in components)
            or len(set(components)) != len(components)
        ):
            raise PDCError(
                f"PDC descriptor '{path}': view '{name}' needs a non-empty list of distinct component "
                "object names."
            )
        parsed[name] = list(components)
    return parsed


VIEW_CONTAINER = "aidrin_views"


def magnitude_graph(n_components: int) -> dict[str, Any]:
    """PDC region-analysis graph: ``magnitude`` = |(c0, ..., c{n-1})| with PDC's built-in.

    The output is lazy, so the server computes it when it is first read.
    """
    inputs = [f"c{i}" for i in range(n_components)]
    return {
        "name": f"aidrin_vector_magnitude_{n_components}",
        "states": [{"name": s, "persistence": "persistent"} for s in inputs]
        + [{"name": "magnitude", "persistence": "persistent", "trigger": "lazy"}],
        "transformations": [
            {
                "name": "vector_magnitude",
                "device": "CPU",
                "location": "builtin",
                "inputs": inputs,
                "outputs": ["magnitude"],
            }
        ],
    }


def view_object_name(components: list[str]) -> str:
    """Name of the server object that stores the magnitude of ``components``.

    Derived from the components, so a view computed once is reused by every
    descriptor and process that asks for the same one, and different views
    never share an object.
    """
    return "aidrin.magnitude:" + ",".join(components)


def resolve_tmpdir(tmpdir: str | None) -> tuple[str, str]:
    """Return ``(absolute path, where it came from)`` for the server's PDC_TMPDIR.

    Precedence matches the PDC client: the descriptor's ``pdc_tmpdir``, then
    ``PDC_TMPDIR``, then PDC's default ``./pdc_tmp`` under the working directory.
    """
    if tmpdir:
        source = '"pdc_tmpdir" in the descriptor'
    elif os.environ.get("PDC_TMPDIR"):
        tmpdir, source = os.environ["PDC_TMPDIR"], "PDC_TMPDIR"
    else:
        tmpdir = DEFAULT_PDC_TMPDIR
        source = 'PDC\'s default ./pdc_tmp, since neither "pdc_tmpdir" in the descriptor nor PDC_TMPDIR is set'
    return os.path.normpath(os.path.abspath(tmpdir)), source


_TCP_ADDRESS = re.compile(r"^(?P<transport>[^:]+)://\[?(?P<host>[^\]/]+?)\]?:(?P<port>\d+)$")


def check_server(tmpdir: str, timeout: float = 2.0, source: str | None = None) -> None:
    """Raise PDCError unless a PDC server looks reachable through ``tmpdir``.

    ``pdc.init()`` blocks and then kills the process when no server answers, so
    this runs first. It needs ``server.cfg`` (a server count, then one address
    per line) and, for TCP-based transports, connects to the first address; a
    leftover ``server.cfg`` from a stopped server fails here instead of in
    ``pdc.init()``. Other transports (e.g. ``ofi+cxi``) are not probed.
    ``source`` says where ``tmpdir`` came from, for the error message.
    """
    cfg = os.path.join(tmpdir, "server.cfg")
    try:
        with open(cfg, encoding="utf-8") as fh:
            lines = [line.strip() for line in fh if line.strip()]
    except OSError:
        origin = f" (from {source})" if source else ""
        raise PDCError(
            f"No PDC server found: '{cfg}'{origin} does not exist. Start pdc_server with this "
            "PDC_TMPDIR, or point \"pdc_tmpdir\" in the descriptor or the PDC_TMPDIR environment "
            "variable at the server's directory."
        ) from None
    match = _TCP_ADDRESS.match(lines[1]) if len(lines) > 1 else None
    if not match or not any(t in match["transport"] for t in ("tcp", "sockets")):
        return
    host, port = match["host"], int(match["port"])
    try:
        with socket.create_connection((host, port), timeout=timeout):
            pass
    except OSError as exc:
        raise PDCError(
            f"No PDC server is listening at {host}:{port} (from '{cfg}'): {exc}. "
            "The server may have stopped and left server.cfg behind."
        ) from None


# PDC_LogLevel (pdc_logger.h)
_LOG_LEVEL_WARNING = 1
_LOG_LEVELS = range(4)  # LOG_LEVEL_ERROR .. LOG_LEVEL_DEBUG


def _pdc_debug_enabled() -> bool:
    try:
        return int(os.environ.get("PDC_DEBUG", "0")) != 0
    except ValueError:
        return False


def configure_pdc_logging(pdc):
    """Route PDC's C logging to stderr and, unless ``PDC_DEBUG`` is set, drop its INFO lines.

    The PDC C library logs every level to stdout by default, which would mix
    with AIDRIN's JSON output, and prints INFO lines on every object access.
    PDCpy does not expose the logger, so call ``setLogFile`` and
    ``setLogLevel`` (pdc_logger.h) through the already-loaded PDCpy
    extension, whose dependencies include libpdc. Warnings and errors are
    kept; set ``PDC_DEBUG=1`` to see everything. Call before ``pdc.init()``.
    Older PDC releases lack these functions; logging is then left alone and a
    warning says so, since PDC's INFO lines will then land on stdout.
    """
    try:
        lib = ctypes.CDLL(pdc.main.__file__)
    except (AttributeError, OSError) as exc:
        _log.warning("Could not load the PDC library to redirect its logging (%s); PDC may log to stdout.", exc)
        return
    missing = [name for name in ("setLogFile", "setLogLevel") if not hasattr(lib, name)]
    if missing:
        _log.warning(
            "This PDC build lacks %s, so its logging stays on stdout and INFO lines are not filtered.",
            " and ".join(missing),
        )
        return
    set_log_file, set_log_level = lib.setLogFile, lib.setLogLevel
    set_log_file.restype = None
    set_log_file.argtypes = [ctypes.c_int, ctypes.c_char_p]
    for level in _LOG_LEVELS:
        set_log_file(level, b"stderr")
    if not _pdc_debug_enabled():
        set_log_level.restype = None
        set_log_level.argtypes = [ctypes.c_int]
        set_log_level(_LOG_LEVEL_WARNING)


class PDCClient:
    """Process-wide PDC connection through PDCpy.

    PDCpy initializes PDC once per process and closes it at exit, and AIDRIN
    calls ``read_file()`` once per metric, so every reader shares this client.
    """

    _instance: PDCClient | None = None
    _lock = threading.Lock()

    def __init__(self, pdc, tmpdir: str):
        self._pdc = pdc
        self.tmpdir = tmpdir
        # Analysis graphs stay open for the life of the process: with PDC's
        # current analysis code, a transfer of a region attached to a closed
        # graph crashes the client.
        self._magnitude_graphs: dict[int, Any] = {}
        self._attached_views: set[str] = set()

    @classmethod
    def get(cls, tmpdir: str | None = None) -> PDCClient:
        requested, source = resolve_tmpdir(tmpdir)
        with cls._lock:
            if cls._instance is not None:
                active = cls._instance.tmpdir
                if requested != active:
                    raise PDCError(
                        f"This process is already connected to the PDC server in '{active}'; "
                        f"cannot also connect to '{requested}' (from {source})."
                    )
                return cls._instance

            pdc = _require_pdcpy()
            if not pdc.ready():
                check_server(requested, source=source)
                # The client library reads PDC_TMPDIR at init to find server.cfg.
                os.environ["PDC_TMPDIR"] = requested
                configure_pdc_logging(pdc)
                try:
                    pdc.init()
                except pdc.PDCError as exc:
                    raise PDCError(f"Could not connect to a PDC server: {exc}") from exc
            cls._instance = cls(pdc, requested)
            return cls._instance

    def check_container(self, name: str):
        try:
            self._pdc.Container.get(name)
        except self._pdc.PDCError as exc:
            raise PDCError(f"PDC container '{name}' not found.") from exc

    def _object(self, name: str):
        try:
            return self._pdc.Object.get(name)
        except self._pdc.PDCError as exc:
            raise PDCError(f"PDC object '{name}' not found.") from exc

    def describe(self, name: str) -> tuple[tuple[int, ...], np.dtype | None]:
        """Return ``(shape, dtype)`` for an object; ``dtype`` is None for types PDCpy cannot map."""
        obj = self._object(name)
        shape = tuple(int(d) for d in obj.dims)
        try:
            dtype = obj.type.as_numpy_type()
        except (self._pdc.PDCError, ValueError):
            dtype = None
        return shape, dtype

    def describe_view(self, components: list[str]) -> tuple[int, ...]:
        """Return the shape of the magnitude of ``components``, checking they can form one."""
        described = [(name, *self.describe(name)) for name in components]
        shapes = {shape for _, shape, _ in described}
        if len(shapes) != 1:
            raise PDCError(
                "Magnitude components must have the same shape; got "
                + ", ".join(f"{name} {shape}" for name, shape, _ in described)
            )
        dtypes = {dtype for _, _, dtype in described}
        if len(dtypes) != 1 or dtypes.pop() not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise PDCError(
                "Magnitude components must all be FLOAT or all be DOUBLE objects; got "
                + ", ".join(f"{name} {dtype if dtype is not None else 'unsupported'}" for name, _, dtype in described)
            )
        return shapes.pop()

    def read_view(self, components: list[str]) -> np.ndarray:
        """Have the server compute the magnitude of ``components`` and read it back.

        The result is stored in the object ``view_object_name(components)``,
        created here on first use. Reading it through an analysis graph makes
        the server compute it the first time; later reads come from storage.
        """
        shape = self.describe_view(components)
        out = self._view_output(components, shape)
        name = view_object_name(components)
        if name not in self._attached_views:
            graph = self._magnitude_graph(len(components))
            try:
                for i, component in enumerate(components):
                    graph.attach(f"c{i}", self._object(component))
                graph.attach("magnitude", out)
            except self._pdc.PDCError as exc:
                raise PDCError(f"Could not set up the PDC view over {', '.join(components)}: {exc}") from exc
            self._attached_views.add(name)
        try:
            return np.asarray(out.get_data().wait())
        except self._pdc.PDCError as exc:
            raise PDCError(f"Computing the magnitude of {', '.join(components)} failed: {exc}") from exc

    def _view_output(self, components: list[str], shape: tuple[int, ...]):
        name = view_object_name(components)
        try:
            out = self._pdc.Object.get(name)
        except self._pdc.PDCError:
            prop = self._pdc.Object.Properties(dims=shape, type=self._pdc.Type.DOUBLE)
            try:
                return self._view_container().create_object(name, prop)
            except self._pdc.PDCError as exc:
                raise PDCError(f"Could not create the PDC view object '{name}': {exc}") from exc
        if tuple(int(d) for d in out.dims) != shape:
            raise PDCError(
                f"PDC view object '{name}' has shape {tuple(out.dims)}, but its components now have shape {shape}."
            )
        return out

    def _view_container(self):
        try:
            return self._pdc.Container.get(VIEW_CONTAINER)
        except self._pdc.PDCError:
            return self._pdc.Container(VIEW_CONTAINER)

    def _magnitude_graph(self, n_components: int):
        """An open analysis graph computing ``magnitude`` from states ``c0``..``c{n-1}``."""
        if n_components in self._magnitude_graphs:
            return self._magnitude_graphs[n_components]
        graph_cls = getattr(self._pdc, "AnalysisGraph", None)
        if graph_cls is None:
            raise PDCError(
                "PDC views need a PDCpy build with region analysis support (pdc.AnalysisGraph, "
                "https://github.com/hpc-io/PDCpy/pull/12) and a PDC build that includes it."
            )
        # The server reads the graph file itself, and it can always read its own PDC_TMPDIR.
        path = os.path.join(self.tmpdir, "aidrin_graphs", f"vector_magnitude_{n_components}.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(magnitude_graph(n_components), fh, indent=2)
        try:
            graph = graph_cls(path)
        except self._pdc.PDCError as exc:
            raise PDCError(f"PDC could not load the magnitude analysis graph '{path}': {exc}") from exc
        self._magnitude_graphs[n_components] = graph
        return graph

    def read(self, name: str) -> np.ndarray:
        """Read a whole object into a NumPy array."""
        obj = self._object(name)
        try:
            obj.type.as_numpy_type()
        except (self._pdc.PDCError, ValueError) as exc:
            raise PDCError(f"PDC object '{name}' has a data type PDCpy cannot read: {exc}") from exc
        try:
            return np.asarray(obj.get_data().wait())
        except self._pdc.PDCError as exc:
            raise PDCError(f"Reading PDC object '{name}' failed: {exc}") from exc


class pdcReader(StructuredFileReader):
    """Read objects, and views derived from them, from a running PDC server named by a ``.pdc`` descriptor."""

    def __init__(self, file_path: str, logger, selected_keys=None, client=None):
        super().__init__(file_path, logger)
        self._explicit_selected_keys = selected_keys
        self._client = client
        self._spec = None

    def _descriptor(self):
        if self._spec is None:
            self._spec = load_descriptor(self.file_path)
        return self._spec

    def _connect(self):
        if self._client is None:
            spec = self._descriptor()
            self._client = PDCClient.get(spec["pdc_tmpdir"])
            if spec["container"]:
                self._client.check_container(spec["container"])
        return self._client

    def _columns(self) -> list[str]:
        """Objects, then views, in descriptor order."""
        spec = self._descriptor()
        return spec["objects"] + list(spec["views"])

    def _describe(self, name: str) -> tuple[tuple[int, ...], np.dtype | None]:
        components = self._descriptor()["views"].get(name)
        if components is None:
            return self._connect().describe(name)
        # The server stores every magnitude as DOUBLE.
        return self._connect().describe_view(components), np.dtype(np.float64)

    def _read_column(self, name: str) -> np.ndarray:
        components = self._descriptor()["views"].get(name)
        if components is None:
            return self._connect().read(name)
        return self._connect().read_view(components)

    def _list_datasets(self) -> list[DatasetEntry]:
        datasets: list[DatasetEntry] = []
        for name in self._columns():
            shape, dtype = self._describe(name)
            datasets.append(
                {
                    "path": name,
                    "shape": shape,
                    "ndim": len(shape),
                    "dtype": str(dtype) if dtype is not None else "unsupported",
                    "size": int(np.prod(shape)) if shape else 0,
                }
            )
        return datasets

    @staticmethod
    def _can_auto_read(datasets) -> bool:
        if len(datasets) == 1:
            return datasets[0]["ndim"] in (1, 2)
        if not all(ds["ndim"] == 1 for ds in datasets):
            return False
        return len({ds["shape"][0] for ds in datasets}) == 1

    def inventory(self) -> InventoryResult:
        datasets = self._list_datasets()
        if not datasets:
            layout = INVENTORY_EMPTY
        elif len(datasets) == 1:
            layout = INVENTORY_SINGLE
        elif self._can_auto_read(datasets):
            layout = INVENTORY_LEGACY
        else:
            layout = INVENTORY_MULTI
        return make_inventory(layout, datasets)

    def parse(self):
        return self._columns()

    def get_metadata(self) -> dict[str, Any]:
        spec = self._descriptor()
        views = {name: {"magnitude": components} for name, components in spec["views"].items()}
        return {"(root)": {"container": spec["container"], "objects": spec["objects"], "views": views}}

    def _selected_objects(self) -> list[str]:
        objects = self._columns()
        keys = self._explicit_selected_keys
        if keys is None:
            return objects
        if isinstance(keys, str):
            keys = [k.strip() for k in keys.split(",") if k.strip()]
        keys = [str(k) for k in keys if k]
        unknown = [k for k in keys if k not in objects]
        if unknown:
            raise PDCError(f"Selected keys not listed in the PDC descriptor: {', '.join(unknown)}")
        repeated = sorted({k for k in keys if keys.count(k) > 1})
        if repeated:
            raise PDCError(f"Selected keys name an object more than once: {', '.join(repeated)}")
        return keys or objects

    def _frame(self, names: list[str]) -> pd.DataFrame | None:
        shapes = {name: self._describe(name)[0] for name in names}
        entries = [{"ndim": len(s), "shape": s} for s in shapes.values()]
        if not self._can_auto_read(entries):
            self.logger.warning(
                "PDC objects %s cannot be combined into one table (shapes %s). Select one object of up to "
                "2 dimensions, or 1D objects of equal length.",
                names,
                [shapes[n] for n in names],
            )
            return None

        if len(names) == 1 and len(shapes[names[0]]) == 2:
            data = self._read_column(names[0])
            df = pd.DataFrame(data, columns=[f"{names[0]}_{i}" for i in range(data.shape[1])])
        else:
            df = pd.DataFrame({name: self._read_column(name) for name in names})
        return df if not df.empty else None

    def read(self):
        names = self._selected_objects()
        df = self._frame(names)
        if df is None:
            # Imported here: file_parser imports this module.
            from aidrin.file_handling.file_parser import ReaderReturnedNone

            raise ReaderReturnedNone(
                f"PDC descriptor '{self.file_path}' selects objects that cannot form one table. Run "
                f"`aidrin inventory {self.file_path}` to see their shapes, then pass --selected-keys (CLI) "
                "or selected_keys=[...] (library) with one object of up to 2 dimensions, or 1D objects of "
                "equal length."
            )
        return df
