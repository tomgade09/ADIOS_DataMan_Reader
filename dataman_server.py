"""
dataman_server.py : listen for clients requesting BP file metadata and data from a local disk and serve using the DataMan protocol

Author: Tom Gade, University of Minnesota
Date: 04 Dec 2025
"""

import os
import re
import adios2
import socket
import threading
import json
import uuid
import numpy as np
import zlib
import time
import struct
import hashlib
import traceback
from queue import Queue
from pathlib import Path
from typing import Union
from concurrent.futures import ThreadPoolExecutor, TimeoutError

from Log import ADIOSDataManLog

VERSION = "2.3.2"

#
# ---------------- Configuration ----------------
#
CONTROL_HOST = "0.0.0.0"
CONTROL_PORT = int(os.environ.get("DATAMAN_CONTROL_PORT", 50001))
DATAMAN_PORT = int(os.environ.get("DATAMAN_PORT", 50002))
MAX_WORKERS = int(os.environ.get("DATAMAN_MAX_WORKERS", 5))
MAX_MSG_LEN = int(os.environ.get("DATAMAN_MAX_MSG_LEN", 10_000_000))
RECV_BUF = 16 * 1024
REQUEST_TIMEOUT = 180.0  # seconds
DATAMAN_BUFSIZE = 128000000
DATAMAN_TIMEOUT = "90.0"
DEFAULT_TIMEOUT = 20.0      # for sockets and semaphore
BASE_FOLDER = "/datasets/"  # name of base folder mounted to docker container
STREAM_METADATA = ["base_folder","dataman_port","dataman_bufsize","dataman_timeout","server_version","shutdown_server","is_debug"]
SERVER_RUNNING = True
DEBUG = False
PERF = True

log = ADIOSDataManLog(time.time(), "ADIOS2 DataMan Server", DEBUG, PERF)


#
# ---------------- Global objects ----------------
#
AD = adios2.Adios()

sem = threading.BoundedSemaphore(MAX_WORKERS)
executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)

# Open files - each open file has associated with it: an ADIOS2 IO and Engine,
open_files_lock = threading.Lock()
open_files = {}  # path -> (fh, io)

sock_lock = threading.Lock()   # Lock for socket operations - send/recv - since we use same socket in multiple threads


#
# ---------------- Utility Functions ----------------
#
def compute_checksum(data: Union[np.ndarray,list], checksum_method: str) -> str:
    """Compute checksum based on configured method."""
    if checksum_method == "crc32":
        return format(zlib.crc32(data.tobytes()) & 0xFFFFFFFF, '08x')
    elif checksum_method == "md5":
        return hashlib.md5(data.tobytes()).hexdigest()
    elif checksum_method == "sha1":
        return hashlib.sha1(data.tobytes()).hexdigest()
    elif checksum_method == "none":
        return ""
    else:
        return "invalid checksum method specified"   # choose to pass message about invalid checksum back to caller


# ---- Data Writing (to stream) Utilities
def fix_start_count(shp: Union[tuple, list], start: list, count: list) -> (list, list):
    # Need to sanitize start and count
    #   - In general, can treat dim mismatches as either an error, and pass the buck back to the caller, or
    #     silently fix - fixing 2) below takes the approach of just steamrolling whatever has been passed in
    #     The issue with treating like an error is that you have to open the file to get dims (which is done here)
    #     Realistically, shape mismatch here is likely just a batched call that is trying to load several vars of
    #     different shapes - taking the "silently fix" approach still returns data, so this is what we do
    # Possible situations (assuming default isn't set - start == [] and count == []):
    #   1) len(shape) == len(start) == len(count)
    #       - GOOD, this is ideally what we want
    #   2) len(shape) == 0
    #       - GOOD, just make sure start = count = []
    #   3) len(shape) == 1, len(start) == len(count) == 2(or 3) AND start[idx] == 0, count[idx] == 1 for fixed idxes
    #       - GOOD AFTER FIX: remove the offending idx(s), then len(start) == len(count) == len(shape) == 1, proper slicing of 1D array
    #   4) len(shape) != 1, len(start) == len(count) != len(shape)
    #       - GOOD AFTER FIX: if len(shape) > len(start) and shape[idx] == 1 for some # idxes >= len(shape) - len(start)
    #           - Then just insert 1, 0 for count, start, respectively, at that location to "pad"
    #       - ERROR!!:        else:  no matter how you slice it, this is just wrong
    # Note, with how the writer writes as of now, the 2) case shouldn't execute
    log.debug("Initial shp: %s, start: %s, count: %s", shp, start, count)

    fail = False
    # 1) doesn't need any fixing
    if len(shp) == len(count):
        pass
    # Fix 2) from above
    elif len(shp) == 0:
        start = []  # steam roll caller's specifications here in an attempt to still provide data
        count = []  # caller will have to ensure enough genericity to use data with unexpected num of dims (i.e. (1,) here)
    # Fix 3) from above
    elif len(shp) == 1 and len(count) > 1:  # above guards: count, start guaranteed to be same length
        start, count = (list(t) for t in zip(*[(s,c) for s,c in zip(start, count) if not (s == 0 and c == 1)]))
        fail = True if len(count) != 1 else False
    # Fix 4) from above, if possible
    elif len(shp) != 1 and len(shp) > len(count):
        n_1 = shp.count(1)
        if n_1 < len(shp)-len(count):
            fail = True
        else:               # Assume all missing dims are at the end - if not right, this will be caught below
            while len(count) < len(shp):
                start.append(0)
                count.append(1)
    else:
        raise ValueError(f"Shape mismatch: var has shape {shp}, request has start {start}, count {count}")

    if fail:
        raise ValueError(f"Attempt to shape start and count to shape failed.  shape {shp}, start {start}, count {count}")

    for dim, (s, c, dimlen) in enumerate(zip(start, count, shp)):
        if s < 0 or c <= 0 or (s + c) > dimlen:
            raise ValueError(f"Out of bounds on dim {dim}: start {s} count {c} dimlen {dimlen}")

    log.debug("Final start: %s, count: %s", start, count)

    return start, count


# ---- File Reading (from disk) Utilities ----
def safe_open_bp(path: str) -> (adios2.IO, adios2.Engine):
    """Open a BP file for read and cache the handle."""
    with open_files_lock:
        if not os.path.exists(path):
            raise FileNotFoundError(f"BP file not found: {path}")
        io = AD.declare_io(uuid.uuid4().hex[:12])
        en = io.open(path, adios2.Mode.Read)
        log.debug("Opened BP file: %s", path)
        return io, en

def safe_close_bp(io: adios2.IO, en: adios2.Engine) -> None:
    log.debug("Closing BP file %s", {io._name})

    en.close()
    AD.remove_io(io._name)

    return io, en

def fix_shape(shp: list) -> list:
    # Purpose is to properly format the tuple used to create appropriately sized numpy arrays
    if len(shp) == 0:
        shp = [1,1]
    elif len(shp) == 1:
        shp = list(shp) + [1,]
    elif len(shp) == 2:
        pass
    elif shp[2] > 1: # len(shp) > 2
        shp = list(shp[0:2])

    return shp

def process_stream_data(fname: str, varname: str, data_list: list, cast_to: str) -> np.ndarray:
    shp = fix_shape(data_list[0].shape) + (1,)

    if len(data_list) > 1:  # multiple steps per variable per file - treat as column-wise data
        if shp[1] > 1 or len(data_list[0].shape) > 2:
            #log.warning(f"multi-step var {varname} in file {fname} has shape {shp}.  Only one 1D slice per step in file will be added to dataset.")
            raise ValueError(f"multi-step var {varname} in file {fname} has shape {shp} with dim 1 > 1.  This is not supported yet.")
        shp = (shp[0], len(data_list), 1)
        data = np.zeros(shp, dtype=cast_to)
        for idat in range(len(data_list)):
            data[:, idat, 0] = data_list[idat]
    else:
        shp = shp + (1,)
        data = np.zeros(shp, dtype=cast_to)
        if len(data_list[0].shape) > 2:
            #log.warning(f"var {varname} in file {fname} has shape {shp} with dims n > 2.  Only (:,:) + (0,)*(n-2) (2D slice) will be added to dataset")
            raise ValueError(f"var {varname} in file {fname} has shape {shp} with dims n > 2.  This is not supported yet.")
        elif len(data_list[0].shape) == 2:
            data[:, :, 0] = data_list[0]
        elif len(data_list[0].shape) == 1:
            data[:, 0, 0] = data_list[0]
        else:
            data[0, 0, 0] = data_list[0]

    return data

def read_from_file(io: adios2.IO, fname: str, varnames: list, cast_to: str = None, start: list = None, count: list = None, buf: dict = None) -> Union[np.ndarray, list]:
    # ---- Step 1: Check inputs ----
    if ((start is None and count is not None) or (count is None and start is not None) or
            (count is not None and start is not None and len(count) != len(start))):
        raise RuntimeError("Start and count must be specified together with same dims or not at all")
    if start is not None and cast_to == "string":
        raise RuntimeError("Start and count are not compatible with cast_to == 'string'")
    if start is None: # with above guards, guaranteed: if start is None, count is None
        start = []    # default value for adios2.IO.open
        count = []    # same

    # ---- Step 2: Read data, check shapes ----
    data_list = []
    with adios2.Stream(fname, "r") as stream:
        for s in stream.steps():
            if buf is not None:
                log.debug("Reading into buffer step: %s, file: %s", stream.current_step(), fname)
            else:
                log.debug("Reading step: %s, file: %s", stream.current_step(), fname)

            for varname in varnames:
                var = stream.inquire_variable(varname)
                shp = var.shape()

                if start != [] and count != []:  # else, just the default of reading everything in the variable
                    st, ct = fix_start_count(shp, start, count)
                else:
                    st = start
                    ct = count

                # cast_to evaluates to same for each step, some duplication here, but need the file open and step started, and it's cheap enough
                cast_to = map_adios_type_to_numpy(cast_to if cast_to is not None else var.type())
                if buf is not None:
                    t1 = time.perf_counter()
                    buf[varname][:,:] = stream.read(var, start=st, count=ct)
                    t2 = time.perf_counter()
                    nbytes = buf[varname].nbytes
                else:
                    t1 = time.perf_counter()
                    data_list.append(stream.read(var, start=st, count=ct))
                    t2 = time.perf_counter()
                    nbytes = data_list[-1].nbytes

                log.debug("Elapsed time: %2.4f s, Gbps: %3.3f - Read var %s data from disk", t2-t1, (8.0*nbytes)/(t2-t1)/1e9, varname)  # Also serves as confirmation that the read completed

    if buf is not None:  # No postprocessing needed
        return buf

    # ---- Step 3: Post process data, if not string ----
    if not isinstance(data_list[0], str):
        return process_stream_data(fname, varname, data_list, cast_to)
    else:
        return data_list


# ---- Other Utilities ----
def get_ts_count_fits_in_buffer(files: list, variables: str, count: list = None, cast_to: str = "") -> (int, int):
    # This function makes assumptions in line with the required usage of this server (guards check for this):
    # 1) all files in 'files' have the same variables (i.e. they are timestep files of the same type - f3d, 3d, 2d, fsourcediag, etc)
    avail_vars = get_available_variables(files[0])

    totmemsize = 0            # One timestep's total memory footprint for all requested vars with requested count, or all elems if count == []
    for vstr in variables:
        var = avail_vars[vstr]

        if count is None or count == []:
            varcount = var["Shape"]
        else:
            varcount = count

        cast_to = cast_to if cast_to is not None else var["Type"]
        varmemsize = np.dtype(map_adios_type_to_numpy(cast_to)).itemsize

        for c in varcount:
            varmemsize *= c

        totmemsize += varmemsize

    if totmemsize > DATAMAN_BUFSIZE:
        raise RuntimeError(f"Anticipated total memory footprint ({totmemsize} B) of one timestep of all requested variables exceeds DataMan Buffer size ({DATAMAN_BUFSIZE} B).  Set a larger DataMan buffer.")

    buf = DATAMAN_BUFSIZE
    ts_in_buf = min(int(buf / totmemsize), len(files))
    steps = int(len(files)/ts_in_buf)
    if len(files) % ts_in_buf and ts_in_buf < len(files):
        steps += 1

    log.debug("Number of ts in buf: %s, tot ts: %s, steps: %s, buf size: %s", ts_in_buf, len(files), steps, buf)

    return ts_in_buf, steps, avail_vars

def get_available_variables(file: str) -> adios2.Variable:
    # Want temp reader since we use begin step
    io, eng = safe_open_bp(file)

    eng.begin_step()
    variables = io.available_variables()
    eng.end_step()

    io, en = safe_close_bp(io, eng)

    try:  # Overwrite string values with cast values, where appropriate
        for key, _ in variables.items():
            variables[key]['AvailableStepsCount'] = int(variables[key]['AvailableStepsCount'])
            variables[key]['SingleValue'] = True if variables[key]['SingleValue'].lower() == "true" else False
            if not variables[key]['SingleValue']:
                variables[key]['Shape'] = [int(item.strip()) for item in variables[key]['Shape'].split(',')]
            else:
                variables[key]['Shape'] = [1, ]
            if variables[key]['Type'] == 'double' or variables[key]['Type'] == 'float':
                variables[key]['Max'] = float(variables[key]['Max'])
                variables[key]['Min'] = float(variables[key]['Min'])
            elif variables[key]['Type'] == 'int64_t' or variables[key]['Type'] == 'int32_t':
                variables[key]['Max'] = int(variables[key]['Max'])
                variables[key]['Min'] = int(variables[key]['Min'])
    except Exception as e:
        log.exception(str(e))  # Not fatal if fail - string / other type can still return - have the caller deal with it

    return variables

def map_adios_type_to_numpy(adios_type: str):
    if isinstance(adios_type, type) and issubclass(adios_type, np.number):
        return adios_type
    match adios_type:
        case "double":
            np_type = np.float64
        case "float":
            np_type = np.float32
            sz = 4
        case "int64_t":
            np_type = np.int64
        case "uint64_t":
            np_type = np.uint64
        case "int32_t":
            np_type = np.int32
            sz = 4
        case "uint32_t":
            np_type = np.uint32
            sz = 4
        case "int16_t":
            np_type = np.int16
            sz = 2
        case "uint16_t":
            np_type = np.uint16
            sz = 2
        case "int8_t":
            np_type = np.int8
            sz = 1
        case "uint8_t":
            np_type = np.uint8
            sz = 1
        case "complex_float":
            np_type = np.complex64
        case "complex_double":
            np_type = np.complex128
            sz = 16
        case "string":
            np_type = str
        case _:
            log.warning(f"unknown adios_type: {adios_type}.  Using double")
            np_type = np.float64

    return np_type

#
# ---------------- Threads ----------------
#
def load_data_thread(n_ts_in_buf: int, chunks: int, vars: dict, q: Queue, meta: dict, varnames: list, files: list, start: list, count: list, cast_to: str):
    try:
        io = AD.declare_io("reader")
        for ch_id in range(chunks):
            if DEBUG:
                t0 = time.perf_counter()

            log.debug("Reading chunk %s of %s, n_ts_in_buf: %s, vars: %s, start: %s, count: %s, cast_to: %s", ch_id, chunks, n_ts_in_buf, varnames, start, count, cast_to)
            chunk_meta = meta.copy()
            vardata = {}                                                                                  # TODO: consider 2-dict ring buffer
            nbytes = 0
            for varname in varnames:
                c = count if count is not None else vars[varname]["Shape"]
                shp = fix_shape(c)
                np_type = map_adios_type_to_numpy(cast_to if cast_to is not None else vars[varname]["Type"])
                vardata[varname] = np.zeros(shape=shp + [n_ts_in_buf,], dtype=np_type)
                nbytes += vardata[varname].nbytes
                log.debug("Buffer array created for variable %s, shape %s, nbytes %s", varname, shp+[n_ts_in_buf,], vardata[varname].nbytes)

            ch_frst = ch_id*n_ts_in_buf
            ch_last = (ch_id+1)*n_ts_in_buf if (ch_id+1)*n_ts_in_buf < len(files) else len(files)
            files_chunk = files[ch_frst:ch_last]
            chunk_meta["chunk_id"] = ch_id
            chunk_meta["chunk_frst"] = ch_frst
            chunk_meta["chunk_last"] = ch_last
            chunk_meta["chunk_size"] = ch_last - ch_frst

            t1 = time.perf_counter()
            view = {}
            for i_f, file in enumerate(files_chunk):
                for varname in varnames:
                    view[varname] = vardata[varname][:, :, i_f]
                read_from_file(io, file, varnames, cast_to, start, count, view)
            t2 = time.perf_counter()
            log.perf(t2-t1, nbytes, "Read data from timesteps' variables from disk into memory, chunk number: %d", ch_id)

            # for varname in varnames:
                # chunk_meta["checksum"][varname] = compute_checksum(vardata[varname], checksum_method)   # TODO: Need to test, turn on later, one checksum per var
            #t3 = time.perf_counter()
            #log.perf(t3-t2, nbytes, "Computed checksum of variable data arrays, chunk number: %d", ch_id)

            q.put((chunk_meta, vardata))
            if DEBUG:
                t4 = time.perf_counter()
                log.perf(t4-t0, nbytes, "Total time of chunk processing (includes blocking due to full queue, size 2) - allocate zeros array, form meta, read data from disk, put to queue")
    except Exception as e:
        q.put(("__ERROR__", str(e)))
    finally:  # Sentinel to signal end of stream
        q.put(None)
        try: AD.remove_io("reader")
        except: pass


#
# ---------------- Request Handling Utilities ----------------
#

# Control Signal and Socket Utils
def recv_bytes(conn: socket.socket, nbytes: int) -> bytes:
    buf = b""
    while len(buf) < nbytes:
        chunk = conn.recv(nbytes - len(buf))
        if chunk == b"":
            raise ConnectionError("Peer closed connection")
        buf += chunk
    return buf

def receive_control_signal(sock_lock: threading.Lock, conn: socket.socket, raise_on_bad_status: bool = False, timeout: float = DEFAULT_TIMEOUT) -> dict:
    with sock_lock:
        conn.settimeout(timeout)
        try:
            raw_len = recv_bytes(conn, 4)  # first 4 bytes of a request indicate number of bytes of signal
        except socket.timeout:
            raise TimeoutError("Timed out waiting for control signal header (i.e. the length of the signal that follows)")

        msg_len = struct.unpack("!I", raw_len)[0]
        log.debug("Receiving message, length: %s", msg_len)

        if msg_len <= 0 or msg_len > MAX_MSG_LEN:
            raise ValueError(f"Invalid control signal length: {msg_len}")

        try:
            payload = recv_bytes(conn, msg_len)
        except socket.timeout:
            raise TimeoutError("Timed out waiting for control signal after receiving header")

    try:
        sig = json.loads(payload.decode("utf-8"))
    except Exception as e:
        raise ValueError(f"Invalid JSON control signal: {payload}") from e
    log.debug("Signal received, sig: ", sig)

    if raise_on_bad_status and sig.get("status", "error") != "ok":
        raise ValueError(f"Control signal status is not 'ok': {sig.get('status', 'error')}")

    return sig

def send_control_signal(sock_lock: threading.Lock, conn: socket.socket, signal: dict, timeout: float = DEFAULT_TIMEOUT) -> dict:
    log.debug("Sending control signal: %s", signal)
    sig = json.dumps(signal).encode("utf-8")

    with sock_lock:
        conn.settimeout(timeout)
        header = struct.pack("!I", len(sig))
        conn.sendall(header + sig)


# Request handlers - parse request, setup disk reads, get metadata
def parse_request(req: dict) -> dict:
    """Basic validation for required fields."""
    log.debug("Parsing request %s", req)
    if not isinstance(req, dict):
        raise ValueError("Request must be a dict")

    reqd_all = ["stream", "variables"]  # All requests must have
    missing = [r for r in reqd_all if r not in req]
    if missing:
        raise ValueError(f"Missing keys '{missing}', all required keys: {reqd_all}, request keys: {req.keys()}")

    if not isinstance(req["variables"], list) or not all(isinstance(v,str) for v in req["variables"]):  # second cond also true if list is empty
        raise ValueError("Variables must be a list of string(s)")

    if len(req["variables"]) == 0:  # Allow caller to request all variables by specifying an empty list or list with only empty string
        req["variables"] = [""]     # Also ensure req["variables"][0] exists

    # return (idx, val, type) for all values that don't conform to the expected type
    f_bad = lambda vals, exp_type : [(i,f,type(f)) for i,f in enumerate(vals) if not isinstance(f,exp_type)]

    # If the request is for variables data from file(s), then req must have either:
    # 1) "files" list of strings
    # 2) "prefix" string ("xgc.f3d.", etc), "folder" string, "numbers" list of ints
    # 3) "prefix" string, "folder" string, "range_start" int, "range_end" int, "range_stride" int
    # Note: this case also applies to "files_metadata", by design
    if req["variables"][0] not in STREAM_METADATA:  # Then variables are to be read from file
        # Handle prefix and folder - ensure correct trailing characters
        if "prefix" in req and req["prefix"][-1] != ".":
            req["prefix"] = req["prefix"] + "."
        if "folder" in req and not (req["folder"][-1] == "/" or req["folder"][-1] == "\\"):
            req["folder"] = req["folder"] + "/"

        prefix_pattern = re.compile(r"^xgc\..*\.$")
        if "prefix" in req and not prefix_pattern.match(req["prefix"]):  # If file prefix does not match pattern "xgc.*."
            raise ValueError(f"Prefix '{req['prefix']}' is not a valid prefix of the form 'xgc.*.")

        # Check for valid request and make different types consistent
        if "files" in req and isinstance(req["files"], list):
            illegal = ["prefix", "folder", "numbers", "range_start", "range_end", "range_stride"]
            if any(v in req for v in illegal):
                raise ValueError(f"If 'files' is specified, all other fields indicating timestep numbers must not be specified (e.g. {illegal})")
            if not all(isinstance(f, str) for f in req["files"]):
                raise ValueError(f"All elements of list 'files' must be of type str, but not all are - wrong ones: (idx,'file',type): {f_bad(req["files"], str)}")
            # XGC.<type>.#####.bp - i.e. timestep files - if one is a timestep file, all others must be the same type of timestep file
            if (len(req["files"]) > 1 and re.fullmatch(r"xgc\.[^.]+\.\d{5}\.bp", os.path.basename(req["files"][0])) and
                not all(os.path.basename(f).split('.')[1] == os.path.basename(req["files"][0]).split('.')[1] for f in req["files"])):
                raise ValueError(f"All timestep files must be of the same type (f3d, 3d, 2d, f2d, fsourcediag, etc)")

        elif "prefix" in req and "folder" in req and "numbers" in req:
            illegal = ["range_start", "range_end", "range_stride"]
            if any(v in req for v in illegal):
                raise ValueError(f"If 'numbers' is specified, can't specify 'range_*' (e.g. {illegal})")
            if not isinstance(req["prefix"], str) or not isinstance(req["folder"], str) or not isinstance(req["numbers"], list):
                raise ValueError(f"'prefix' and 'folder' must be a string, 'numbers' must be a list of ints")
            if not all(isinstance(n, int) for n in req["numbers"]):
                raise ValueError(f"All elements of list 'numbers' must be ints, but not all are - wrong ones: (idx,'number',type): {f_bad(req['numbers'], int)}")

            req["files"] = [(req["folder"] + req["prefix"] + f"{n:05d}" + ".bp") for n in req["numbers"]]

        elif "prefix" in req and "folder" in req and "range_start" in req and "range_end" in req and "range_stride" in req:
            illegal = ["numbers"]
            if any(v in req for v in illegal):
                raise ValueError(f"If 'range*' are specified, can't specify 'numbers'")
            if (not isinstance(req["prefix"], str) or not isinstance(req["folder"], str) or not isinstance(req["range_start"], int)
                or not isinstance(req["range_end"], int) or not isinstance(req["range_stride"], int)):
                raise ValueError(f"'prefix' and 'folder' must be a string, 'range_start', 'range_end', and 'range_stride' must be ints'")

            req["numbers"] = list(range(req["range_start"], req["range_end"]+req["range_stride"], req["range_stride"]))  # works whether stride is pos or neg
            req["files"] = [(req["folder"] + req["prefix"] + f"{n:05d}" + ".bp") for n in req["numbers"]]                # assumes range is endpoint inclusive

        else:
            raise ValueError(f"Unable to deduce files requested.  Received req: {req}")

        req.pop("range_start", None)       # leave only a list of files
        req.pop("range_end", None)
        req.pop("range_stride", None)
        req.pop("folder", None)
        req.pop("prefix", None)
    #else: # Nothing needs changing with stream metadata - presence of "variables" and "stream" already checked for

    if req["variables"] == [""]:
        req["variables"] = [get_available_variables(req["files"][0]).keys()]

    return req

def handle_request(req: dict, s: socket.socket) -> dict:
    """Process a full request with one file/timestep, potentially many variables.  Assumes request is valid - this is the caller's responsibility"""
    try:
        io = AD.declare_io(req["stream"])
        io.set_engine("DataMan")
        io.set_parameters({"IPAddress": CONTROL_HOST,
                           "Port": str(DATAMAN_PORT),
                           "Timeout": DATAMAN_TIMEOUT,
                           "RendezvousReaderCount": "1",
                           "MaxStepBufferSize": str(DATAMAN_BUFSIZE),
                           "TransportMode": "reliable"})

        stream = req["stream"]
        files = req["files"]                     # It is the caller's responsibility to request BASE_FOLDER or know it in advance - file locs must be right
        variables = req.get("variables")         # User must specify variables - this is checked in parse_request as a req'd variable
        cast_to = req.get("cast_to", None)       # If None, data is not cast at all - just returned as whatever type it is on disk
        # checksum_method = req.get("checksum_method","none")     # if not specified, assume caller doesn't want checksum
        start = req.get("start",None)  # start at 0 if starts is None
        count = req.get("count",None)  # count is set to [len(dim)] if counts in None

        meta = {"status": "ok",        # Template for defining the variable on the stream
                "chunk_id": 0,
                "chunk_frst": 0,
                "chunk_last": 0,
                "chunk_len": 0 }

        n_ts_in_buf, steps, avail_vars = get_ts_count_fits_in_buffer(files, variables, count, cast_to)

        # Start separate thread whose job it is to load data to the queue - dataman starts transfer after loaded
        q = Queue(maxsize=2)
        file_load_thread = threading.Thread(target=load_data_thread,args=(n_ts_in_buf, steps, avail_vars, q, meta.copy(),
                                                                          variables, files, start, count, cast_to))
        file_load_thread.start()

        varmeta = io.define_variable("meta", json.dumps(meta))
        var_list = []
        #buf = {}
        #for varname in variables:
        #    shp = fix_shape(avail_vars[varname]["Shape"]) + [n_ts_in_buf,]
        #    np_type = map_adios_type_to_numpy(cast_to if cast_to is not None else avail_vars[varname]["Type"])
        #    # I really don't like doing this... but in order for data to be written without deadlock/invalid access
        #    # a properly sized array needs to be specified in advance - specify an empty array of the right type
        #    buf[varname] = np.empty(shp, dtype=np_type)
        #    var_list.append(io.define_variable(varname, buf[varname], buf[varname].shape, [0]*len(shp), buf[varname].shape, True))

        for varname in variables:
            s = count if count is not None else avail_vars[varname]["Shape"]
            shp = fix_shape(s) + [n_ts_in_buf,]
            np_type = map_adios_type_to_numpy(cast_to if cast_to is not None else avail_vars[varname]["Type"])
            var_list.append(io.define_variable(varname, np.empty(shp, dtype=np_type), shp, [0]*len(shp), shp, True))

        log.info(f"Writing meta and data: {variables}")
        step_idx = -1
        nbytes = 0
        t_dm_sync = time.perf_counter()

        with adios2.Stream(io, io._name, "w") as stream:
            log.debug("Elapsed time: %2.4f s - Time spent waiting for reader", time.perf_counter()-t_dm_sync)
            for _ in stream.steps(steps):
                t0_d = time.perf_counter()  # Debug timestep 0 for this loop
                step_idx += 1
                chunk_data = q.get()
                t0 = time.perf_counter()    # Non-debug timestep 0, Used to measure dataman write performance without considering queue waiting
                log.debug("Elapsed time: %2.4f s - Time waited for queue to be loaded", t0-t0_d)

                if chunk_data is None:
                    break
                meta, data = chunk_data

                stream.write(varmeta, json.dumps(meta.copy()))
                for v in var_list:
                    log.debug("Writing variable: %s to stream, shape: %s, step: %s", v.name(), v.shape(), step_idx)
                    stream.write(v,data[v.name()])
                    nbytes += data[v.name()].nbytes

                t1 = time.perf_counter()
                log.perf(t1-t0, nbytes, "Wrote data to DataMan stream")
                log.debug("Elapsed time: %2.4f s - Total stream loop time", t1-t0_d)

        if q.get() is not None:
            raise RuntimeError("Writer appears not to have consumed all data - sentinel 'None' not reached")

        file_load_thread.join()

        AD.remove_io(io._name)

        return {"status":"ok","message":"request served"}
    except Exception as e:
        try:   # try to destroy IO if it's been declared successfully
            AD.remove_io(io._name)
        except:
            pass
        return {"status":"error", "message":f"{type(e).__name__}(handle_request : {e})"}


# -------------------- Control TCP listener --------------------
def handle_control_connection(conn: socket.socket) -> None:
    request_lock = False
    try:
        log_thread_handle = log.begin_log()

        # ---- Step 1: Acquire semaphore ----
        request_lock = sem.acquire(timeout=DEFAULT_TIMEOUT)
        if not request_lock:
            try:
                resp = {"status":"error","message":"server busy"}
            except Exception:
                pass
            conn.close()
            return


        # ---- Step 2: Receive Request, Validate, and Ack ----
        req = receive_control_signal(sock_lock, conn)
        req = parse_request(req)
        # ---- Step 2a: Handle special cases (e.g. request folder, port, etc) ----
        # Check special cases first - file metadata and stream metadata
        if req["variables"][0].lower() == "file_metadata":
            msg = get_available_variables(req["files"][0])   # Each file_metadata request is required to be sent separately, more files will just be silently ignored
            send_control_signal(sock_lock, conn, {"status": "ok", "message": msg})
        elif req["variables"][0].lower() == "base_folder":
            send_control_signal(sock_lock, conn, {"status": "ok", "message": BASE_FOLDER})
        elif req["variables"][0].lower() == "dataman_port":
            send_control_signal(sock_lock, conn, {"status": "ok", "message": str(DATAMAN_PORT)})
        elif req["variables"][0].lower() == "dataman_bufsize":
            if "bufsize" in req and isinstance(req["bufsize"], int):        # if this key is in dict, caller wants to set new bufsize, otherwise return existing
                global DATAMAN_BUFSIZE
                DATAMAN_BUFSIZE = req["bufsize"]
            elif "bufsize" in req and not isinstance(req["bufsize"], int):  # caller wants to change bufsize, but didn't specify right type
                send_control_signal(sock_lock, conn, {"status": "error", "message": f"bufsize is not int, buffer size not changed from {DATAMAN_BUFSIZE}"})
            send_control_signal(sock_lock, conn, {"status": "ok", "message": DATAMAN_BUFSIZE})
        elif req["variables"][0].lower() == "dataman_timeout":
            send_control_signal(sock_lock, conn, {"status": "ok", "message": DATAMAN_TIMEOUT})
        elif req["variables"][0].lower() == "server_version":
            send_control_signal(sock_lock, conn, {"status": "ok", "message": VERSION})
        elif req["variables"][0].lower() == "is_debug":
            if "debug" in req:
                global DEBUG
                DEBUG = req["debug"]      # This isn't checked for in "parse_request", but will throw here if not present
                log.set_debug(DEBUG)
            send_control_signal(sock_lock, conn, {"status": "ok", "message": DEBUG})
        elif req["variables"][0].lower() == "shutdown_server":
            send_control_signal(sock_lock, conn, {"status":"ok", "message":"server shutting down"})
            global SERVER_RUNNING     # Kill switch just in case
            SERVER_RUNNING = False
        else:
            for f in req["files"]:
                if not Path(f).exists():
                    send_control_signal(sock_lock, conn, {"status": "error", "message": "file not found"})
                    raise ValueError(f"File not found, {f}")
            send_control_signal(sock_lock, conn, {"status":"ok","message":"Request validated.  Serving."})
            global REQUEST_TIMEOUT
            REQUEST_TIMEOUT = max(float(len(req["files"])*360/500),30.0)  # Need to adjust timeout - larger requests take longer - estimate ~360 sec / 500 files

            # ---- Step 3: Handle Request - Read variables from a specified file ----
            future = executor.submit(handle_request, req, conn)
            try:
                result = future.result(timeout=REQUEST_TIMEOUT)
            except Exception as e:
                future.cancel()
                log.exception("Exception raised handling request, %s(%s)", type(e).__name__, e)
                traceback.print_exc()
                result = {"status":"error","message":str(e)}

            try:
                send_control_signal(sock_lock, conn, result)
                #receive_control_signal(sock_lock, conn, True)  # Wait for ack back so we know when to move to next request
            except Exception as e:
                log.exception("Send/recv final control signal exception, %s", e)

        log.info(f"Handled request:")
        log.info(f"\tVariables: {req.get('variables')}")
        log.info(f"\tNum Files: {len(req.get('files'))}")
        log.info(f"\tStream:    {req.get('stream')}")
    except Exception as e:
        log.exception(f"{type(e).__name__}({e})")
        traceback.print_exc()
    finally:
        try: log.end_log(log_thread_handle)
        except: pass
        try: conn.close()
        except: pass
        try:
            if request_lock:
                sem.release()
        except: pass

def control_listener() -> None:
    # We don't try / except here, because if this fails, the program has fatally crashed - pass exception to OS
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR,1)
    s.bind((CONTROL_HOST, CONTROL_PORT))
    s.listen(16)
    print(f"dataman_server : Control listener running on {CONTROL_HOST}:{CONTROL_PORT}")
    print("")

    while SERVER_RUNNING:
        try:
            conn, addr = s.accept()
            t = threading.Thread(target=handle_control_connection,args=(conn,),daemon=True)
            t.start()
            log.info(f"Request handling complete for addr {addr}")
            print("")
            print("")
        except Exception as e:  # Treat request exceptions as non-fatal (inside while True) - discard request and keep listening
            print("ERROR: dataman_server : control_listener() : ", type(e).__name__,e)
            traceback.print_exc()
        #finally:
            #conn.close()  # is executed inside handle_control_connection - t.start() does not block so if done here, the conn closes right away

    s.close()


if __name__ == "__main__":
    try:
        print("================================================================")
        print(f"dataman_server : Version {VERSION} : Starting server on control:{CONTROL_PORT}, dataman:{DATAMAN_PORT}")
        control_listener()
    except KeyboardInterrupt:
        executor.shutdown(wait=True)
    finally:
        print("Shutting down")
        print("================================================================")