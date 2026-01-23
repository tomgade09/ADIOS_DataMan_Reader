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
import subprocess
from queue import Queue
from pathlib import Path
from typing import Union
from contextvars import copy_context
from concurrent.futures import ThreadPoolExecutor, TimeoutError, as_completed

from Log import ADIOSDataManLog

VERSION = "2.5.1"
#GIT_HASH = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD']).decode('ascii').strip()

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
DATAMAN_BUFSIZE = 1024_000_000
DATAMAN_TIMEOUT = "120.0"
DEFAULT_TIMEOUT = 20.0      # for sockets and semaphore
BASE_FOLDER = "/datasets/"  # name of base folder mounted to docker container
#BASE_FOLDER = "F:\\"
STREAM_METADATA = ["base_folder","dataman_port","dataman_bufsize","dataman_timeout","server_version","shutdown_server","is_debug","is_perf","last_succ"]
CONCURRENT_READS = 4
SERVER_RUNNING = True
DEBUG = False
PERF = True

last_lock = threading.Lock()   # lock for updating timesteps
LAST_SUCC = {}                 # dict of last successful dataman buffer write per stream, format {stream:time.time()}

# Max buffer size to autonegotiate if original request doesn't fit in buffer
# Be careful here - dataman will allocate a buffer for each step and deallocate only after client reads that step
# If reader is slow / writer is a lot faster, system memory may fill up
#MAX_DM_BUFSIZE = 2_048_000_000  # Not implemented now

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

# -------- File Reading (from disk) Utilities --------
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


# -------- Other Utilities --------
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

def get_ts_count_fits_in_buffer(files: list, variables: str, count: list = None, cast_to: str = "") -> (int, int):
    # This function makes assumptions in line with the required usage of this server (guards check for this):
    # 1) all files in 'files' have the same variables (i.e. they are timestep files of the same type - f3d, 3d, 2d, fsourcediag, etc)
    avail_vars = get_available_variables(files[0])

    totmemsize = 0            # One timestep's total memory footprint for all requested vars with requested count, or all elems if count == []
    for vstr in variables:
        var = avail_vars[vstr]

        varcount = var["Shape"] if count is None or count == [] else count

        cast_to = cast_to if cast_to is not None else var["Type"]
        varmemsize = np.dtype(adios2.type_adios_to_numpy(cast_to)).itemsize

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


#
# ---------------- Load Data Thread ----------------
#
def fix_shape(shape: list) -> (list, list, list):
    # Purpose is to properly format the tuple used to create appropriately sized numpy arrays and ensure count, start match
    if len(shape) == 0:
        shape = [1,1]
    elif len(shape) == 1:
        shape = list(shape) + [1,]
    else:
        pass

    return shape

def read_from_file_into_buf(io: adios2.IO, buf: dict, fname: str, varnames: list, start: list = None, count: list = None) -> None:
    nbytes = 0
    dt = 0
    with adios2.Stream(fname, "r") as stream:
        for s in stream.steps():
            if buf is not None:
                log.debug("Reading into buffer step: %s, file: %s", stream.current_step(), fname)
            else:
                log.debug("Reading step: %s, file: %s", stream.current_step(), fname)

            for varname in varnames:
                var = stream.inquire_variable(varname)

                t1 = time.perf_counter()
                #stream.read_in_buffer(var, buf[varname], start=start, count=count)  # doesn't read all data for some odd reason
                buf[varname][...] = stream.read(var, start=start, count=count)
                if DEBUG and not np.isfinite(buf[varname]).all():
                    log.warning("Some inf and/or NaN data exists in array, file %s, var %s", fname, varname)
                t2 = time.perf_counter()

                dt += t2-t1
                nbytes += buf[varname].nbytes

    log.debug("Elapsed time: %2.4f s, Gbps: %3.3f - Averaged file data read from disk, num vars %s", dt, (8.0*nbytes)/1e9/dt, len(varnames))

def load_data_thread(n_ts_in_buf: int, chunks: int, vars_attrs: dict, q: Queue, meta: dict, varnames: list, files: list, start: list, count: list, cast_to: str):
    try:
        io = AD.declare_io("reader")

        if ((start is None and count is not None) or (count is None and start is not None) or
                (count is not None and start is not None and len(count) != len(start))):
            raise RuntimeError("Start and count must be specified together with same dims or not at all")
        if start is not None and cast_to == "string":
            raise RuntimeError("Start and count are not compatible with cast_to == 'string'")
        if start is None:  # with above guards, guaranteed: if start is None, count is None
            start = []     # default value for adios2.IO.open
            count = []     # same

        for ch_id in range(chunks):
            if DEBUG:
                t0 = time.perf_counter()

            log.debug("Reading chunk %s of %s, n_ts_in_buf: %s, vars: %s, start: %s, count: %s, cast_to: %s", ch_id, chunks, n_ts_in_buf, varnames, start, count, cast_to)
            chunk_meta = meta.copy()
            vardata = {}
            nbytes = 0

            for varname in varnames:
                shp = vars_attrs[varname]["Shape"] if count is None or count == [] else count
                # handles arbitrary number of dims, 0D and 1D padded to 2D [1,1], so dim of buffer >= 3
                shp = fix_shape(shp) + [n_ts_in_buf,] if len(files) > 1 else shp
                np_type = adios2.type_adios_to_numpy(vars_attrs[varname]["Type"])
                vardata[varname] = np.empty(shape=shp, dtype=np_type)
                nbytes += vardata[varname].nbytes

            ch_frst = ch_id*n_ts_in_buf
            ch_last = (ch_id+1)*n_ts_in_buf if (ch_id+1)*n_ts_in_buf <= len(files) else len(files)
            files_chunk = files[ch_frst:ch_last]
            chunk_meta["status"] = "ok"
            chunk_meta["message"] = ""
            chunk_meta["chunk_id"] = ch_id
            chunk_meta["chunk_frst"] = ch_frst
            chunk_meta["chunk_last"] = ch_last
            chunk_meta["chunk_size"] = ch_last - ch_frst

            t1 = time.perf_counter()
            futures = {}

            with ThreadPoolExecutor(max_workers=CONCURRENT_READS) as executor:
                for i_f, file in enumerate(files_chunk):
                    view = {}
                    for varname in varnames:
                        view[varname] = vardata[varname][..., i_f] if len(files) > 1 else vardata[varname]

                    #read_from_file_into_buf(io, view, file, varnames, start, count)
                    # this is done to mitigate file errors - there may be a few lingering in my dataset due to drive firmware failure during transfer
                    future = executor.submit(read_from_file_into_buf, io, view, file, varnames, start, count)
                    futures[future] = file

                for future in as_completed(futures):
                    file = ""  # in case getting filename fails
                    try:
                        file = futures[future]
                        future.result(timeout=DEFAULT_TIMEOUT)
                    except Exception as e:
                        raise RuntimeError(f"File read timeout.  File may be corrupted: {file}") from e

            if cast_to is not None:
                np_type = adios2.type_adios_to_numpy(cast_to)
                for varname in varnames:
                    if cast_to != vars_attrs[varname]["Type"]:
                        vardata[varname] = vardata[varname].astype(np_type)
            t2 = time.perf_counter()  # includes casting / etc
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
        q.put(({"status":"error", "message":str(e)}, np.zeros(1)))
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
        #log.debug("Receiving message, length: %s", msg_len)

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
    #log.debug("Signal received, sig: ", sig)

    if raise_on_bad_status and sig.get("status", "error") != "ok":
        raise ValueError(f"Control signal status is not 'ok': {sig.get('status', 'error')}")

    return sig

def send_control_signal(sock_lock: threading.Lock, conn: socket.socket, signal: dict, timeout: float = DEFAULT_TIMEOUT) -> dict:
    #log.debug("Sending control signal: %s", signal)
    sig = json.dumps(signal).encode("utf-8")

    with sock_lock:
        conn.settimeout(timeout)
        header = struct.pack("!I", len(sig))
        conn.sendall(header + sig)


# -------- Request handlers - parse request, setup disk reads, get metadata --------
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
                "message": "",
                "chunk_id": 0,
                "chunk_frst": 0,
                "chunk_last": 0,
                "chunk_len": 0 }

        n_ts_in_buf, steps, avail_vars = get_ts_count_fits_in_buffer(files, variables, count, cast_to)

        # Start separate thread whose job it is to load data to the queue - dataman starts transfer after loaded
        q = Queue(maxsize=2)

        ctx = copy_context()      # Allows capturing "ContextVar"s - thread-local variables - the only one is in Log to capture t0 at thread start
        file_load_thread = threading.Thread(target=ctx.run,args=(load_data_thread, n_ts_in_buf, steps, avail_vars, q,
                                                                 meta.copy(), variables, files, start, count, cast_to))
        file_load_thread.start()

        varmeta = io.define_variable("meta", json.dumps(meta))
        var_list = []
        first_chunk = q.get()
        first_meta, first_data = first_chunk

        for varname in variables:
            shp = first_data[varname].shape
            var_list.append(io.define_variable(varname, first_data[varname], shp, [0]*len(shp), shp, True))

        log.info("Writing meta and data: %s", log.truncate_arg(variables))
        step_idx = -1
        nbytes = 0
        t_dm_sync = time.perf_counter()

        with adios2.Stream(io, io._name, "w") as stream:
            log.debug("Elapsed time: %2.4f s - Time spent waiting for reader", time.perf_counter()-t_dm_sync)
            for _ in stream.steps(steps):
                t0_d = time.perf_counter()  # Debug timestep 0 for this loop
                step_idx += 1
                if step_idx != 0:
                    chunk_data = q.get()
                else:
                    chunk_data = first_chunk

                t0 = time.perf_counter()    # Non-debug timestep 0, Used to measure dataman write performance without considering queue waiting
                log.debug("Elapsed time: %2.4f s - Time waited for queue to be loaded", t0-t0_d)

                if chunk_data is None:
                    break
                meta, data = chunk_data
                if meta.get("status","ok") == "error":
                    raise RuntimeError("Chunk %s read indicates error.  Aborting.  Message %s", step_idx, meta.get("message",""))

                stream.write(varmeta, json.dumps(meta.copy()))
                for v in var_list:
                    stream.write(v,data[v.name()])
                    nbytes += data[v.name()].nbytes

                t1 = time.perf_counter()
                log.perf(t1-t0, nbytes, "Wrote data to DataMan stream")
                log.debug("Elapsed time: %2.4f s - Total stream loop time", t1-t0_d)

                with last_lock:
                    global LAST_SUCC
                    LAST_SUCC[stream] = time.time()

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
    global LAST_SUCC
    global REQUEST_TIMEOUT
    global DEBUG
    global PERF
    global SERVER_RUNNING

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
                DEBUG = req.get("debug", DEBUG)   # if key is not present, is request to get value, not set
                log.set_debug(DEBUG)
            send_control_signal(sock_lock, conn, {"status": "ok", "message": DEBUG})
        elif req["variables"][0].lower() == "is_perf":
            if "perf" in req:
                PERF = req.get("perf", PERF)
                log.set_perf(PERF)
            send_control_signal(sock_lock, conn, {"status": "ok", "message": PERF})
        elif req["variables"][0].lower() == "last_succ":
            send_control_signal(sock_lock, conn, {"status": "ok", "message":LAST_SUCC.get(req.get("stream","none"), None)})
        elif req["variables"][0].lower() == "shutdown_server":
            send_control_signal(sock_lock, conn, {"status":"ok", "message":"server shutting down"})
            SERVER_RUNNING = False  # Kill switch just in case
        else:
            for f in req["files"]:
                if not Path(f).exists():
                    send_control_signal(sock_lock, conn, {"status": "error", "message": "file not found"})
                    raise ValueError(f"File not found, {f}")
            send_control_signal(sock_lock, conn, {"status":"ok","message":"Request validated.  Serving."})
            REQUEST_TIMEOUT = max(float(len(req["files"])*360/500),30.0)  # Need to adjust timeout - larger requests take longer - estimate ~360 sec / 500 files

            # ---- Step 3: Handle Request - Read variables from a specified file ----
            future = executor.submit(handle_request, req, conn)
            try:
                #result = future.result(timeout=REQUEST_TIMEOUT)
                result = future.result(timeout=None)
            except Exception as e:
                future.cancel()
                log.exception("Exception raised handling request, %s(%s)", type(e).__name__, e)
                traceback.print_exc()
                result = {"status":"error","message":str(e)}

            try:
                send_control_signal(sock_lock, conn, result)
                # receive_control_signal(sock_lock, conn, True)
            except Exception as e:
                log.exception("Send/recv final control signal exception, %s", e)

        with last_lock:
            LAST_SUCC.pop(req["stream"], None)

        log.info("Successfully handled request:")
        log.info("\tStream:    %s", req.get('stream'))
        log.info("\tFiles:     %s", log.truncate_arg(req.get('files')))
        log.info("\tVariables: %s", log.truncate_arg(req.get('variables')))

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
            print("================================================================")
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