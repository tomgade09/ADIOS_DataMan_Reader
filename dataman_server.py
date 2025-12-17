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
#open_files = {}  # path -> (fh, io)


writers_lock = threading.Lock()
writers = {}     # stream_name -> persistent DataMan writer object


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
            io = AD.declare_io(path + stream)
            en = io.open(path, adios2.Mode.Read)
            return io, en
    except Exception as e:
        raise RuntimeError(f"dataman_server:safe_open_bp:  Error opening file: {e}")

#def get_writer(stream: str):
#    """Get or create persistent DataMan writer for a stream."""
#    with writers_lock:
#        if stream in writers:
#            return writers[stream][0], writers[stream][1]
#        io = AD.declare_io(f"dataman_{stream}")
#        io.set_engine("DataMan")
#        io.set_parameters({"IPAddress": "0.0.0.0",
#                           "Port": str(DATAMAN_PORT),
#                           "Timeout": "5",
#                           "RendezvousReaderCount": "0"})
#        try:
#            en = io.open(stream, adios2.Mode.Write)
#        except Exception as e:
#            print(e)
#            raise
#        writers[stream] = (io, en)
#        return io, en

#def close_writer(name: str = None):
#    with writers_lock:
#        if name is None:
#            for (io,writer) in writers.values():
#                try:
#                    writer.close()
#                    AD.remove_io(io._name)
#                except Exception:
#                    pass
#            writers.clear()
#        else:
#            try:
#                io, en = writers.pop(name)
#                en.close()
#                AD.remove_io(io._name)
#            except Exception as e:
#                print(f"dataman_server:close_writer:  Failed to close writer {name}")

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
    en.close()
    AD.remove_io(io._name)
    io = None
    en = None

    return 1

#def write_to_stream(io: adios2.IO, writer: adios2.Engine, meta: dict, data=None):
#    writer.begin_step()

#    mv = io.inquire_variable("meta")
#    if mv is None:
#        mv = io.define_variable("meta", json.dumps(meta), [])
#    writer.put(mv, json.dumps(meta))

#    # TODO: Need to adjust for type - strings, char array, ints, doubles, floats, bools, etc
#    if data is not None:  # data array is already sized to pass the entire thing - only requested slice is read from the BP
#        count = data.shape
#        payload_var = io.inquire_variable("payload")
#        if payload_var is not None:
#            io.remove_variable("payload")
#        payload_var = io.define_variable("payload", data, shape=count)
#        payload_var.set_selection([[0]*len(count), count])
#        writer.put(payload_var, data)

#    writer.end_step()

def get_available_variables(file):
    # Want temp reader since we use begin step
    io, eng = safe_open_bp(file, uuid.uuid4().hex[:12])
    eng.begin_step()
    variables = io.available_variables()
    eng.end_step()

    eng.close()
    AD.remove_io(io._name)
    io = None     # destroy instances
    eng = None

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
            return False, f"missing field '{r}'"
    return True, f"Request validated.  Processing."

def handle_variable(path: str, variable: str, start: list, count: list, stream: str, checksum_method: str, cast_to: str = None):
    """Read a slice from a BP file and write a DataMan step."""
    try:
        # ---- Step 1: Open BP file ----
        file_io, file_en = safe_open_bp(path, stream)    # ret: File engine, IO
        #stream_io, writer_en = get_writer(stream)       # ret: Dataman stream engine, IO

        var = file_io.inquire_variable(variable)
        cast_to = map_adios_type_to_numpy(cast_to if cast_to is not None else var.type())
        if var is None:
            raise RuntimeError(f"dataman_server:handle_slice:  Variable {variable} not found in file: {path}")

        if start is None:
            start = [0]*len(var.shape())
        if count is None:
            count = var.shape()

        # ---- Step 2: Iterate through all available "steps" in file on disk, read to array ----
        shape = var.shape()
        # multiple timesteps, variable 1D case: caller specifies 1D count and start - cannot slice out different elements from each step
        # if caller doesn't specify enough start or count locations to match number of dims of shape
        if len(shape) != len(start) or len(shape) != len(count):
            raise ValueError(f"dataman_server:handle_slice:  Shape mismatch: var has {len(shape)} dims, num steps {file_en.steps()}, request has {len(start)}")
        for dim, (s, c, dimlen) in enumerate(zip(start, count, shape)):
            if s < 0 or c <= 0 or (s + c) > dimlen:
                raise ValueError(f"dataman_server:handle_slice:  Out of bounds on dim {dim}: start {s} count {c} dimlen {dimlen}")

        data_list = []

        while True:  # For some reason, can't count on the returned value from .steps() - it's not accurate - need to read until fail
            s = file_en.begin_step(adios2.StepMode.Read, 0.0)
            if s != adios2.StepStatus.OK:
                break

            if cast_to is not str:
                var.set_selection([start, count])
                tmp = np.zeros(tuple(count), dtype=map_adios_type_to_numpy(var.type()))  # read in original data format, cast below
            else:
                tmp = str

            file_en.get(var, tmp)
            file_en.perform_gets()
            file_en.end_step()

            data_list.append(tmp)

        if cast_to is not str:
            data = np.zeros(data_list[0].shape + (len(data_list),), dtype=cast_to)
            for ii in range(len(data_list)):
                data[:, ii] = data_list[ii].astype(cast_to)
        else:
            data = data_list

        # Compute checksum
        checksum = compute_checksum(data, checksum_method)


        # ---- Step 3: Write to stream ----
        stream_io = AD.declare_io(f"dataman_{stream}")
        stream_io.set_engine("DataMan")
        stream_io.set_parameters({"IPAddress": "0.0.0.0",
                                  "Port": str(DATAMAN_PORT),
                                  "Timeout": "5",
                                  "RendezvousReaderCount": "0"})

        meta_step = {
            "status":"ok",
            "variable":variable,
            "shape":list(data.shape),
            "dtype":str(data.dtype),
            "adios_type":str(var.type()),
            "checksum":checksum
        }
        write_to_stream(stream_io, writer_en, meta_step, data)

        file_en.close()
        AD.remove_io(file_io._name)
        file_en = None
        file_io = None

        return True
    except Exception as e:
        # Send error step
        try:
            writer, io = get_writer(stream)
            meta_err = {"status":"error","message":str(e)}
            write_to_stream(writer, io, meta_err)
        except Exception:
            pass
        return False

def handle_request(req):
    """Process a full request with batch files/timesteps.  Assumes request is valid - this is the caller's responsibility"""
    try:
        stream = req["stream"]

        file = req["file"]
        # TODO: uncomment these below lines, or sanitize inputs better
        #file = re.sub(r"\\", "/", file)
        #file = re.sub(r"[a-zA-Z]:/", BASE_FOLDER, file)
        # Attempt to recover from file not found - linux-esque fnames may have up to one invalid folder appended to the front
        #if not os.path.exists(file):         # checking the modified name is not done here - read will fail later on and be handled appropriately
        #    dir, fname = os.path.split(file)
        #    if not os.path.exists(dir):
        #        dir = dir.split('/')[2:]     # assumes leading forward slash
        #        delim = '/'
        #        file = BASE_FOLDER + '/' + delim.join(dir) + file
        #    else:
        #        pass # if base dir is correct, caller passed a wrong file name

        starts = req.get("start",None)  # start at 0 if starts is None
        counts = req.get("count",None)  # count is set to [len(dim)] if counts in None

        variables = req.get("variables",None)  # reads all variables if set to None
        if variables is None:
            variables = list(get_available_variables(file).keys())
        elif variables[0] == "file_metadata":
            writer, io = get_writer(stream)
            write_to_stream(io, writer, get_available_variables(file))
            return True
        elif variables[0] == "close_writer":
            close_writer(stream)
            return True

        checksum_method = req.get("checksum_method","none")
        cast_to = req.get("cast_to",None)

        for iv, variable in zip(range(len(variables)), variables):
            get_num_chunks(file, variable)  # for now, just checks that the variable all fits in the buffer - throws exception if not
            success = handle_variable(file, variable, starts[iv], counts[iv], stream, checksum_method, cast_to)
            if not success:
                return {"status":"error", "message":f"Failure reading variable {variable}"}

        return {"status":"ok","message":"slices written"}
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
        conn.settimeout(5.0)
        while True:
            chunk = conn.recv(RECV_BUF)
            if not chunk:
                break
            data += chunk
            if b"\n" in chunk:
                break

        # ---- Step 2: Validate Request and Ack ----
        s = data.decode("utf-8").strip()
        if not s:
            raise ValueError("empty request")

        req = json.loads(s)

        valid, msg = validate_request(req)
        if not valid:
            resp = {"status":"error","message":msg}
            conn.sendall((json.dumps(resp)+"\n").encode("utf-8"))
            return
        else:
            resp = {"status":"ok","message":msg}
            conn.sendall((json.dumps(resp)+"\n").encode("utf-8"))

        # ---- Step 3: Handle Request ----
        future = executor.submit(handle_request, req)
        try:
            result = future.result(timeout=REQUEST_TIMEOUT)
            conn.sendall((json.dumps(result)+"\n").encode("utf-8"))
        except TimeoutError:
            future.cancel()
            resp = {"status":"error","message":"request timed out"}
            conn.sendall((json.dumps(resp)+"\n").encode("utf-8"))
        except Exception as e:
            resp = {"status":"error","message":str(e)}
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
        close_writer()


if __name__ == "__main__":
    try:
        control_listener()
    except KeyboardInterrupt:
        print("Shutting down")
        close_writer()
        executor.shutdown(wait=True)