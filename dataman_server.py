"""
dataman_server.py : listen for clients requesting BP file metadata and data from a local disk and serve using the DataMan protocol

Written in coordination with ChatGPT, which recommended the approach and provided template code, which was reviewed by the author
Author: Tom Gade, University of Minnesota
Date: 04 Dec 2025
"""

import os
import sys
import re
import adios2
import socket
import threading
import json
import traceback
import uuid
import numpy as np
import zlib
import hashlib
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import time

# -------------------- Configuration --------------------
CONTROL_HOST = "0.0.0.0"
CONTROL_PORT = int(os.environ.get("DATAMAN_CONTROL_PORT", 50001))
DATAMAN_PORT = int(os.environ.get("DATAMAN_PORT", 50002))
MAX_WORKERS = int(os.environ.get("DATAMAN_MAX_WORKERS", 5))
RECV_BUF = 16 * 1024
REQUEST_TIMEOUT = 300  # seconds
DATAMAN_BUF = 128000000
BASE_FOLDER = "/datasets/"  # name of base folder mounted to docker container

print(f"Starting dataman_server on control:{CONTROL_PORT}, dataman:{DATAMAN_PORT}")


# -------------------- Global objects --------------------
AD = adios2.Adios()

sem = threading.BoundedSemaphore(MAX_WORKERS)
executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)

# Open files - each open file has associated with it: an ADIOS2 IO and Engine,
open_files_lock = threading.Lock()
open_files = {}  # path -> (fh, io)
#writers_lock = threading.Lock()
#writers = {}     # stream_name -> persistent DataMan writer object


# -------------------- Utility functions --------------------
def compute_checksum(data: np.ndarray, checksum_method) -> str:
    """Compute checksum based on configured method."""
    if checksum_method == "crc32":
        return format(zlib.crc32(data.tobytes()) & 0xFFFFFFFF, '08x')
    elif checksum_method == "md5":
        return hashlib.md5(data.tobytes()).hexdigest()
    elif checksum_method == "sha1":
        return hashlib.sha1(data.tobytes()).hexdigest()
    else:
        return ""  # none

def safe_open_bp(path: str, stream: str):
    """Open a BP file for read and cache the handle."""
    try:
        with open_files_lock:
            if not os.path.exists(path):
                raise FileNotFoundError(f"dataman_server:safe_open_bp:  BP file not found: {path}")
            io = AD.declare_io(stream)
            en = io.open(path, adios2.Mode.Read)
            print(f"dataman_server:safe_open_bp:  Opened BP file: {path}")
            return io, en
    except Exception as e:
        raise RuntimeError(f"dataman_server:safe_open_bp:  Error opening file: {e}")

def safe_close_bp(io: adios2.IO, en: adios2.Engine):
    print(f"dataman_server:safe_close_bp:  Closed BP file")

    en.close()
    AD.remove_io(io._name)
    io = None  # Want to destroy instances here so the destructors are called in C++
    en = None  # but no clue if this actually works

    return io, en

def get_num_chunks(file: str, variable: str, cast_to: str = ""):
    io, en = safe_open_bp(file, uuid.uuid4().hex[:12])
    en.begin_step()

    var = io.inquire_variable(variable)

    size = 1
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

    if size > DATAMAN_BUF:
        raise ValueError(f"dataman_server:get_num_chunks:  data size too large for dataman buffer size: {DATAMAN_BUF}")

    en.end_step()
    io, en = safe_close_bp(io, en)

    return 1

def write_to_stream(conn, io: adios2.IO, meta: dict, varnames: list = None, data: list = None):
    if varnames is not None and data is None:
        raise RuntimeError("dataman_server:write_to_stream:  cannot specify varnames and not data")
    if data is not None and varnames is None:
        raise RuntimeError("dataman_server:write_to_stream:  cannot specify data and not varnames")

    isdata = data is not None and varnames is not None

    io.set_engine("DataMan")
    io.set_parameters({"IPAddress": "0.0.0.0",
                       "Port": str(DATAMAN_PORT),
                       "Timeout": "5",
                       "RendezvousReaderCount": "1"})
    try:
        meta = json.dumps(meta)
    except:
        pass

    varmeta = io.define_variable("meta", meta)
    if isdata:
        var = []
        for varname, vardata in zip(varnames, data):
            var.append(io.define_variable(varname, vardata, vardata.shape, [0] * len(vardata.shape), vardata.shape, True))
    try:
        if conn is not None:
            conn.sendall((json.dumps({"status": "ok", "message": "writer ready"}) + "\n").encode("utf-8"))  # Send ACK - now the writer is ready
        with adios2.Stream(io, io._name, "w") as stream:
            for _ in stream.steps(1):
                print(f"write_to_stream:  Writing meta and data: {varnames}")
                stream.write(varmeta, meta)
                if isdata:
                    for v, vardata in zip(var, data):
                        stream.write(v, vardata)
    except Exception as e:
        print(e)

    return


def read_from_file(fname: str, varname: str, cast_to, start = None, count = None):
    # Check inputs
    if (start is None and count is not None) or (count is None and start is not None):
        raise RuntimeError("dataman_server:read_from_file:  start and count must be specified together or not at all")
    elif start is not None and cast_to == str:
        raise RuntimeError("dataman_server:read_from_file:  start and count are not compatible with cast_to == str")
    if start is None:
        start = []
    if count is None:
        count = []

    # Read data - check shapes
    data_list = []
    with adios2.Stream(fname, "r") as stream:
        for _ in stream.steps():
            stepStatus = stream.step_status()
            var = stream.inquire_variable(varname)

            shape = var.shape()
            if start != [] and count != []:
                if len(shape) != len(start) or len(shape) != len(count):
                    raise ValueError(f"dataman_server:handle_slice:  Shape mismatch: var has {len(shape)} dims, num steps {stream.steps()}, request has {len(start)}")
                for dim, (s, c, dimlen) in enumerate(zip(start, count, shape)):
                    if s < 0 or c <= 0 or (s + c) > dimlen:
                        raise ValueError(f"dataman_server:handle_slice:  Out of bounds on dim {dim}: start {s} count {c} dimlen {dimlen}")

            cast_to = map_adios_type_to_numpy(cast_to if cast_to is not None else (var.type() if var is not None else "double"))
            print(f"read_from_file:  Reading var: {varname} from file: {fname} step: {stream.current_step()}")
            data_list.append(stream.read(var, start=start, count=count))

    # Post process data, if not string
    if not isinstance(data_list[0], str):
        shp = data_list[0].shape
        if len(data_list) > 1:   # multiple steps per variable per file - treat as column-wise data
            if (len(shp) == 2 and shp[1] > 1) or len(shp) > 2:
                print(f"dataman_server:read_from_file:  WARNING: var {varname} in file {file} has unexpected shape.  Only one 1D slice per step in file will be added to dataset.")
            shp = shp[0] + (len(data_list),1,) if len(shp) > 1 else shp
            data = np.zeros(shp, dtype=cast_to)
            for idat in range(len(data_list)):
                data[:,idat,0] = data_list[idat]
        else:
            if (len(shp) == 3 and shp[2] > 1) or (len(shp) > 3):
                print(f"dataman_server:read_from_file:  WARNING: var {varname} in file {file} has unexpected shape.  Only one 2D slice will be added to dataset.")
            shp = (1,) if len(shp) == 0 else shp
            shp = shp + (1,) if len(shp) == 1 else shp  # make sure array is len 2
            shp = shp[0:1] if len(shp) > 2 else shp
            shp = shp + (1,)
            data = np.zeros(shp, dtype=cast_to)
            if len(data_list[0].shape) > 1:
                data[:,:,0] = data_list[0]
            elif len(data_list[0].shape) == 1:
                data[:,0,0] = data_list[0]
            else:
                data[0,0,0] = data_list[0]

        return data
    else:
        return data_list



def get_available_variables(file):
    # Want temp reader since we use begin step
    io, eng = safe_open_bp(file, uuid.uuid4().hex[:12])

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
            print(f"dataman_server:map_adios_type_to_numpy:  Warning: unknown adios_type: {adios_type}.  Using double")
            np_type = np.float64

    return np_type


# -------------------- Request handling --------------------
def validate_request(req):
    """Basic validation for required fields."""
    if not isinstance(req, dict):
        return False, "request must be a dict"
    required = ["stream", "file"]
    for r in required:
        if r not in req:
            return False, f"missing field '{r}', all required fields: {required}"
    return True, f"Request validated.  Processing."

def handle_request(req, conn):
    """Process a full request with one file/timestep, potentially many variables.  Assumes request is valid - this is the caller's responsibility"""
    persist_io = True
    try:
        if persist_io:    # If io is none, a temp one will be created later
            io = AD.declare_io(req["stream"])
        else:
            io = None

        stream = req["stream"]
        file = req["file"]    # It is the caller's responsibility to request BASE_FOLDER or know it in advance - this file loc must be right
        variables = req.get("variables", [""])  # reads all variables if set to None
        if variables == [""]:
            #variables = list(get_available_variables(file).keys())
            raise ValueError("dataman_server:handle_request:  Variables cannot be empty")

        starts = req.get("start",[None]*len(variables))  # start at 0 if starts is None
        counts = req.get("count",[None]*len(variables))  # count is set to [len(dim)] if counts in None

        checksum_method = req.get("checksum_method","none")
        cast_to = req.get("cast_to",None)

        data = []
        for iv, variable in zip(range(len(variables)), variables):
            get_num_chunks(file, variable)  # for now, just checks that the variable all fits in the default-sized buffer - throws exception if not
            data.append(read_from_file(file, variable, cast_to, starts[iv], counts[iv]))

        #checksum = compute_checksum(data, checksum_method)
        checksum = "none"

        # ---- Step 2: Write to stream ----
        meta_step = {
            "status":"ok",
            "variables":variables,
            "checksum":checksum
        }
        write_to_stream(conn, io, meta_step, variables, data)

        if persist_io:
            AD.remove_io(io._name)

        return {"status":"ok","message":"request served"}
    except Exception as e:
        return {"status":"error","message":str(e)}


# -------------------- Control TCP listener --------------------
def handle_control_connection(conn, addr):
    # ---- Step 0: Acquire semaphore ----
    acquired = sem.acquire(timeout=10)
    if not acquired:
        try:
            resp = {"status":"error","message":"server busy"}
            conn.sendall((json.dumps(resp)+"\n").encode("utf-8"))
        except Exception:
            pass
        conn.close()
        return

    # ---- Step 1: Receive Request ----
    try:
        data = b""
        conn.settimeout(10.0)
        while True:
            chunk = conn.recv(RECV_BUF)
            if not chunk:
                break
            data += chunk
            if b"\n" in data:
                break

        # ---- Step 2: Validate Request and Ack ----
        s = data.decode("utf-8").strip()
        if not s:
            raise ValueError("empty request")
        req = json.loads(s)

        valid, msg = validate_request(req)
        # ---- Step 2a: Handle special cases (e.g. request folder, port, etc) ----
        if not valid:
            resp = {"status":"error","message":msg}
            conn.sendall((json.dumps(resp)+"\n").encode("utf-8"))       # Send NACK
            return
        else:
            ret = False
            if req["variables"][0] == "base_folder":
                msg = BASE_FOLDER
                ret = True
            if req["variables"][0] == "file_metadata":
                msg = get_available_variables(req["file"])
                ret = True
            if req["variables"][0] == "dataman_port":
                msg = DATAMAN_PORT
                ret = True
            resp = {"status":"ok","message":msg}
            if ret:
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))  # Send ACK
                return                                                   # else, we send ACK when writer starts


        # ---- Step 3: Handle Request - Read variables from a specified file ----
        future = executor.submit(handle_request, req, conn)
        try:
            result = future.result(timeout=REQUEST_TIMEOUT)
            conn.sendall((json.dumps(result)+"\n").encode("utf-8"))
        except TimeoutError:
            future.cancel()
            resp = {"status":"error","message":"request timed out"}
            conn.sendall((json.dumps(resp)+"\n").encode("utf-8"))
        except Exception as e:
            resp = {"status":"error","message":str(e)}
            print(e)
            conn.sendall((json.dumps(resp)+"\n").encode("utf-8"))
    finally:
        try:
            conn.close()
        except Exception:
            pass
        sem.release()

def control_listener():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR,1)
    s.bind((CONTROL_HOST, CONTROL_PORT))
    s.listen(16)
    print(f"Control listener running on {CONTROL_HOST}:{CONTROL_PORT}")
    try:
        while True:
            conn, addr = s.accept()
            t = threading.Thread(target=handle_control_connection,args=(conn,addr),daemon=True)
            t.start()
    finally:
        s.close()


if __name__ == "__main__":
    try:
        control_listener()
    except KeyboardInterrupt:
        print("Shutting down")
        executor.shutdown(wait=True)