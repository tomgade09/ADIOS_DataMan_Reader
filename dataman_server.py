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
import hashlib
import traceback
from pathlib import Path
from typing import Union
from concurrent.futures import ThreadPoolExecutor, TimeoutError

from Log import ADIOSDataManLog

VERSION = "pre 2.0 branch cache reads and send"

#
# ---------------- Configuration ----------------
#
CONTROL_HOST = "0.0.0.0"
CONTROL_PORT = int(os.environ.get("DATAMAN_CONTROL_PORT", 50001))
DATAMAN_PORT = int(os.environ.get("DATAMAN_PORT", 50002))
MAX_WORKERS = int(os.environ.get("DATAMAN_MAX_WORKERS", 5))
RECV_BUF = 16 * 1024
REQUEST_TIMEOUT = 10  # seconds
DATAMAN_BUFSIZE = 1024000000
DATAMAN_TIMEOUT = "30.0"
BASE_FOLDER = "/datasets/"  # name of base folder mounted to docker container
STREAM_METADATA = ["base_folder","dataman_port","dataman_bufsize","dataman_timeout","server_version","shutdown_server","switch_debug"]
SERVER_RUNNING = True
DEBUG = False

log = ADIOSDataManLog(time.time(), "ADIOS2 DataMan Server", DEBUG)


#
# ---------------- Global objects ----------------
#
AD = adios2.Adios()

sem = threading.BoundedSemaphore(MAX_WORKERS)
executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)

# Open files - each open file has associated with it: an ADIOS2 IO and Engine,
open_files_lock = threading.Lock()
open_files = {}  # path -> (fh, io)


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
    log.debug(f"Initial shp: {shp}, start: {start}, count: {count}")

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

    log.debug(f"Final start: {start}, count: {count}")

    return start, count

def write_to_stream(io: adios2.IO, meta: dict, varnames: list = None, data: list = None) -> None:
    if varnames is not None and data is None:
        raise RuntimeError("Cannot specify varnames and not data")
    if data is not None and varnames is None:
        raise RuntimeError("Cannot specify data and not varnames")

    isdata = data is not None and varnames is not None

    io.set_engine("DataMan")
    io.set_parameters({"IPAddress": CONTROL_HOST,
                       "Port": str(DATAMAN_PORT),
                       "Timeout": DATAMAN_TIMEOUT,
                       "RendezvousReaderCount": "1",
                       "MaxStepBufferSize": str(DATAMAN_BUFSIZE),
                       "TransportMode": "reliable"})
    try:  # non-fatal error, just pass and full send if failure
        meta = json.dumps(meta)
    except:
        pass

    varmeta = io.define_variable("meta", meta)
    if isdata:
        var = []
        for varname, vardata in zip(varnames, data):
            var.append(io.define_variable(varname, vardata, vardata.shape, [0] * len(vardata.shape), vardata.shape, True))

    with adios2.Stream(io, io._name, "w") as stream:
        for _ in stream.steps(1):
            log.info(f"Writing meta and data: {varnames}")
            stream.write(varmeta, meta)
            if isdata:
                for v, vardata in zip(var, data):
                    log.debug(f"Writing variable: {v.name()} to stream, shape: {vardata.shape}, {v.shape()}")
                    stream.write(v, vardata)


# ---- File Reading (from disk) Utilities ----
def safe_open_bp(path: str) -> (adios2.IO, adios2.Engine):
    """Open a BP file for read and cache the handle."""
    with open_files_lock:
        if not os.path.exists(path):
            raise FileNotFoundError(f"BP file not found: {path}")
        io = AD.declare_io(uuid.uuid4().hex[:12])
        en = io.open(path, adios2.Mode.Read)
        log.info(f"Opened BP file: {path}")
        return io, en

def safe_close_bp(io: adios2.IO, en: adios2.Engine) -> None:
    log.debug(f"Closing BP file {io._name}")

    en.close()
    AD.remove_io(io._name)

    return io, en

def process_stream_data(fname: str, varname: str, data_list: list, cast_to: str) -> np.ndarray:
    log.debug(f"Shape data_list[0]: {data_list[0].shape}, cast_to: {cast_to}")

    shp = data_list[0].shape
    if len(data_list) > 1:  # multiple steps per variable per file - treat as column-wise data
        if (len(shp) == 2 and shp[1] > 1) or len(shp) > 2:
            log.warning(f"var {varname} in file {fname} has unexpected shape.  Only one 1D slice per step in file will be added to dataset.")
        shp = shp[0] + (len(data_list), 1,) if len(shp) > 1 else shp
        data = np.zeros(shp, dtype=cast_to)
        for idat in range(len(data_list)):
            data[:, idat, 0] = data_list[idat]
    else:
        if (len(shp) == 3 and shp[2] > 1) or (len(shp) > 3):
            log.warning(f"var {varname} in file {fname} has unexpected shape.  Only one 2D slice will be added to dataset.")
        shp = (1,) if len(shp) == 0 else shp
        shp = shp + (1,) if len(shp) == 1 else shp  # make sure array is len 2
        shp = shp[0:1] if len(shp) > 2 else shp
        shp = shp + (1,)
        data = np.zeros(shp, dtype=cast_to)
        if len(data_list[0].shape) > 1:
            data[:, :, 0] = data_list[0]
        elif len(data_list[0].shape) == 1:
            data[:, 0, 0] = data_list[0]
        else:
            data[0, 0, 0] = data_list[0]

    return data

def read_from_file(fname: str, varname: str, cast_to: str = None, start: list = None, count: list = None) -> Union[np.ndarray, list]:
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
        for _ in stream.steps():
            stepStatus = stream.step_status()
            var = stream.inquire_variable(varname)
            shp = var.shape()

            if start != [] and count != []:  # else, just the default of reading everything in the variable
                st, ct = fix_start_count(shp, start, count)
            else:
                st = start
                ct = count

            # cast_to evaluates to same for each step, some duplication here, but need the file open and step started, and it's cheap enough
            cast_to = map_adios_type_to_numpy(cast_to if cast_to is not None else var.type())
            log.info(f"Reading start: {st}, count: {ct}, var: {varname} from file: {fname} step: {stream.current_step()}")
            data_list.append(stream.read(var, start=st, count=ct))

    # ---- Step 3: Post process data, if not string ----
    if not isinstance(data_list[0], str):
        return process_stream_data(fname, varname, data_list, cast_to)
    else:
        return data_list

# ---- Other Utilities ----
def check_buf_size(file: str, variable: str, cast_to: str = "") -> int:
    # DEPRECIATED: still checks var size, but does not check if all variables requested fit into memory
    #     The current approach is to just define a large buffer size on server and let 'er buck
    io, en = safe_open_bp(file)
    en.begin_step()

    var = io.inquire_variable(variable)

    size = io.num_steps(var)
    var_t = var.type() if cast_to == "" else cast_to
    match var_t:
        case "double":
            size *= 8
        case "float":
            size *= 4
        case "int64_t":
            size *= 8
        case "int32_t":
            size *= 4
        case _: # catch all - if we can't detect type, assume an upper limit of 8 bytes per data thing
            size *= 8

    for dim in var.shape():
        size *= dim

    if size > DATAMAN_BUFSIZE:
        raise ValueError(f"Data size too large for dataman buffer size: {DATAMAN_BUFSIZE}")

    en.end_step()
    try:
        io, en = safe_close_bp(io, en)
    except Exception as e:    # Don't want this to stop execution - we consider this a non-fatal error - so we catch
        log.warning(f"Failed to close BP file (but apparently successfully opened) {file}")

    return 1

def get_available_variables(file: str) -> adios2.Variable:
    # Want temp reader since we use begin step
    io, eng = safe_open_bp(file)

    eng.begin_step()
    variables = io.available_variables()
    eng.end_step()

    io, en = safe_close_bp(io, eng)

    return variables  # leave as strings - we'll cast on client

def map_adios_type_to_numpy(adios_type: str):
    match adios_type:
        case "double":
            np_type = np.float64
        case "float":
            np_type = np.float32
        case "int64_t":
            np_type = np.int64
        case "uint64_t":
            np_type = np.uint64
        case "int32_t":
            np_type = np.int32
        case "uint32_t":
            np_type = np.uint32
        case "int16_t":
            np_type = np.int16
        case "uint16_t":
            np_type = np.uint16
        case "int8_t":
            np_type = np.int8
        case "uint8_t":
            np_type = np.uint8
        case "complex_float":
            np_type = np.complex64
        case "complex_double":
            np_type = np.complex128
        case "string":
            np_type = str
        case _:
            log.warning(f"unknown adios_type: {adios_type}.  Using double")
            np_type = np.float64

    return np_type


#
# ---------------- Request Handling Utilities ----------------
#
def receive_control_signal(conn: socket.socket, timeout: float = 10.0, raise_on_error: bool = True) -> dict:
    data = b""
    conn.settimeout(timeout)
    while True:
        chunk = conn.recv(RECV_BUF)
        if not chunk:
            break
        data += chunk
        if b"\n" in data:
            break

    sig = {}  # defined in case the try block throws
    try:
        s = data.decode("utf-8").strip()
        if not s:
            raise ValueError("Empty control signal")
        sig = json.loads(s)

        log.debug(f"Received and decoded signal: {sig}")
    except:
        # Only attempt to fix the signal if decode fails
        if not isinstance(sig, dict):
            log.debug(f"Signal did not decode to dict properly.  Trying to find status: ok")
            # if something happened to the signal, still try to find "status":"ok" in the str(data)
            if str(data).find('"status":"ok"') > 1 or str(data).find('\\"status\\":\\"ok\\"'):
                log.debug(f"Found status: ok, despite failure to decode to dict. data: {data}")
                sig = {"status":"ok","message":data}
            else:
                log.debug(f"Did not find status:ok in text string.  data: {data}")
                sig = {"status":"error","message":str(data)}
        else:
            if "status" not in data:
                log.debug(f"data decoded to dict properly.  'status' not found.  adding status: error")
                sig["status"] = "error"

    # Signals can be 1) file / data requests in which case "status" won't exist, but "stream" will, 2) ACKs, which are exactly opposite
    # So this raise covers ACKs that aren't "status":"ok"
    if raise_on_error and sig.get("status") != "ok" and sig.get("stream") is None:
        raise RuntimeError(f"Server indicated error or 'status' was not found in signal, raw signal: {data}, cleaned signal: {sig}")

    return sig

def send_control_signal(conn: socket.socket, signal: dict, is_ack: bool = True, raise_on_error: bool = True) -> dict:
    conn.sendall((json.dumps(signal) + "\n").encode("utf-8"))
    ack = {"status":"ok"}
    if not is_ack:   # If it's not an ack, need to wait for the ack
        ack = receive_control_signal(conn, 10.0, raise_on_error)   # receive_control_signal checks ack automatically
    return ack

def parse_request(req: dict) -> dict:
    """Basic validation for required fields."""
    log.debug(f"Parsing request {req}")
    if not isinstance(req, dict):
        raise ValueError("Request must be a dict")

    reqd_all = ["stream", "variables"]  # All requests must have
    for r in reqd_all:
        if r not in req:
            raise ValueError(f"Missing field '{r}', all required fields: {reqd_all}, request: {req}")

    if not isinstance(req["variables"], list):
        raise ValueError("Variables must be a list of string(s)")

    # If the request is for variables data from file(s), then req must have either:
    # 1) "files" list of strings
    # 2) "prefix" string ("xgc.f3d.", etc), "folder" string, "numbers" list of ints
    # 3) "prefix" string, "folder" string, "range_start" int, "range_end" int, "range_stride" int
    # Note: this case also applies to "files_metadata", by design
    if req["variables"][0] not in STREAM_METADATA:  # Then variables are to be read from file
        # Handle prefix and folder - ensure correct trailing characters
        if "prefix" in req and req["prefix"][-1] != ".":
            req["prefix"] = req["prefix"] + "."
        if "prefix" in req:
            pattern = re.compile(r"^xgc\..*\.$")
            if not pattern.match(req["prefix"]):
                raise ValueError(f"Prefix '{req['prefix']}' is not a valid prefix of the form 'xgc.*.")
        if "folder" in req and not (req["folder"][-1] == "/" or req["folder"][-1] == "\\"):
            req["folder"] = req["folder"] + "/"

        # Check for valid request and make different types consistent
        if "files" in req and isinstance(req["files"], list):  # 1)
            for f in req["files"]:
                if not isinstance(f, str):
                    raise ValueError(f"All elements of list 'files' must be of type {str}, but is {type(f)}")
            if "prefix" in req or "folder" in req or "numbers" in req or "range_start" in req or "range_end" in req or "range_stride" in req:
                raise ValueError(f"If 'files' is specified, all other fields indicating timestep numbers must not be specified")
        elif "prefix" in req and "folder" in req and "numbers" in req:
            if "range_start" in req or "range_end" in req or "range_stride" in req:
                raise ValueError(f"Can't specify 'range_*' if 'numbers' is in request")
            if not isinstance(req["prefix"], str) or not isinstance(req["folder"], str) or not isinstance(req["numbers"], int):
                raise ValueError(f"'prefix' and 'folder' must be a string, 'numbers' must be a list of ints")

            req["files"] = [(req["folder"] + req["prefix"] + f"{n:05d}" + ".bp") for n in req["numbers"]]
        elif "prefix" in req and "folder" in req and "range_start" in req and "range_end" in req and "range_stride" in req:
            if "numbers" in req:
                raise ValueError(f"Can't specify 'numbers' if 'range_*' is in request")
            if (not isinstance(req["prefix"], str) or not isinstance(req["folder"], str) or not isinstance(req["range_start"], int)
                or not isinstance(req["range_end"], int) or not isinstance(req["range_stride"], int)):
                raise ValueError(f"'prefix' and 'folder' must be a string, 'range_start', 'range_end', and 'range_stride' must be ints'")

            req["numbers"] = list(range(req["range_start"], req["range_end"]+req["range_stride"], req["range_stride"]))  # works whether stride is pos or neg
            req["files"] = [(req["folder"] + req["prefix"] + f"{n:05d}" + ".bp") for n in req["numbers"]]
        else:
            raise ValueError(f"Unable to deduce files requested.  Received req: {req}")

        req.pop("range_start", None)
        req.pop("range_end", None)
        req.pop("range_stride", None)
        req.pop("folder", None)
        req.pop("prefix", None)
    #else: # Nothing needs changing with stream metadata - presence of "variables" and "stream" already checked for

    return req

def handle_request(req: dict) -> dict:
    """Process a full request with one file/timestep, potentially many variables.  Assumes request is valid - this is the caller's responsibility"""
    try:
        io = AD.declare_io(req["stream"])

        stream = req["stream"]
        file = req["files"][0]    # It is the caller's responsibility to request BASE_FOLDER or know it in advance - this file loc must be right
        variables = req.get("variables", [""])   # User must specify variables - this is checked in validate_request as a req'd variable
        if variables == [""]:
            raise ValueError("Variables cannot be empty")

        starts = req.get("start",None)  # start at 0 if starts is None
        counts = req.get("count",None)  # count is set to [len(dim)] if counts in None

        #checksum_method = req.get("checksum_method","")     # if not specified, assume caller doesn't want checksum
        cast_to = req.get("cast_to",None)

        data = []
        for iv, variable in zip(range(len(variables)), variables):
            data.append(read_from_file(file, variable, cast_to, starts, counts))

        #checksum = compute_checksum(data, checksum_method)   # TODO: Need to test, turn on later, determine how to pass checksums back to client (one per var?)
        checksum = ""

        # ---- Step 2: Write to stream ----
        meta_step = {
            "status":"ok",
            "variables":variables,
            "checksum":checksum
        }
        write_to_stream(io, meta_step, variables, data)

        AD.remove_io(io._name)

        return {"status":"ok","message":"request served"}
    except Exception as e:
        try:   # try to destroy IO if it's been declared successfully
            AD.remove_io(io._name)
        except:
            pass
        #raise append_text_to_exception("handle_request : ",e)
        return {"status":"error", "message":f"{type(e).__name__}(handle_request : {e})"}


# -------------------- Control TCP listener --------------------
def handle_control_connection(conn: socket.socket) -> None:
    request_lock = False
    try:
        log_thread_handle = log.begin_log()

        # ---- Step 1: Acquire semaphore ----
        request_lock = sem.acquire(timeout=10)
        if not request_lock:
            try:
                resp = {"status":"error","message":"server busy"}
            except Exception:
                pass
            conn.close()
            return


        # ---- Step 2: Receive Request, Validate, and Ack ----
        req = receive_control_signal(conn)
        req = parse_request(req)
        # ---- Step 2a: Handle special cases (e.g. request folder, port, etc) ----
        # Check special cases first - file metadata and stream metadata
        if req["variables"][0].lower() == "file_metadata":
            msg = get_available_variables(req["files"][0])   # Each file_metadata request is required to be sent separately
            send_control_signal(conn, {"status": "ok", "message": msg})
        elif req["variables"][0].lower() == "base_folder":
            send_control_signal(conn, {"status": "ok", "message": BASE_FOLDER})
        elif req["variables"][0].lower() == "dataman_port":
            send_control_signal(conn, {"status": "ok", "message": str(DATAMAN_PORT)})
        elif req["variables"][0].lower() == "dataman_bufsize":
            send_control_signal(conn, {"status": "ok", "message": str(DATAMAN_BUFSIZE)})
        elif req["variables"][0].lower() == "dataman_timeout":
            send_control_signal(conn, {"status": "ok", "message": DATAMAN_TIMEOUT})
        elif req["variables"][0].lower() == "server_version":
            send_control_signal(conn, {"status": "ok", "message": VERSION})
        elif req["variables"][0].lower() == "switch_debug":
            global DEBUG
            DEBUG = req["debug"]      # This isn't checked for in "parse_request", but will throw here if not present
            log.set_debug(DEBUG)
            send_control_signal(conn, {"status": "ok", "message": DEBUG})
        elif req["variables"][0].lower() == "shutdown_server":
            send_control_signal(conn, {"status":"ok", "message":"server shutting down"})
            global SERVER_RUNNING     # Kill switch just in case
            SERVER_RUNNING = False
        else:
            for f in req["files"]:
                if not Path(f).exists():
                    send_control_signal(conn, {"status": "error", "message": "file not found"})
                    raise ValueError("File does not exist")
            send_control_signal(conn, {"status":"ok","message":"Request validated.  Serving."})

            # ---- Step 3: Handle Request - Read variables from a specified file ----
            future = executor.submit(handle_request, req)
            try:
                result = future.result(timeout=REQUEST_TIMEOUT)
                ack = send_control_signal(conn, result, True)  # Wait for ack back so we know when to move to next request
            except Exception as e:
                future.cancel()
                print(type(e).__name__,"dataman_server : ",e)
                traceback.print_exc()   # not sure if my catching of exceptions, appending text, then rethrowing will prevent accurate traceback...
                result = {"status":"error","message":str(e)}
                send_control_signal(conn, result)
        log.info(f"Handled request:")
        log.info(f"\tVariables: {req.get('variables')}")
        log.info(f"\tFiles:     {req.get('files')}")
        log.info(f"\tStream:    {req.get('stream')}")
    except Exception as e:
        log.exception(f"{type(e).__name__}({e})")
        traceback.print_exc()
    finally:
        log.end_log(log_thread_handle)
        conn.close()
        if request_lock:
            sem.release()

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
            print(f"Request handling complete for addr {addr}")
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