"""
dataman_server.py : listen for clients requesting BP file metadata and data from a local disk and serve using the DataMan protocol

Written in coordination with ChatGPT, which recommended the approach and provided template code, which was reviewed by the author
Author: Tom Gade, University of Minnesota
Date: 04 Dec 2025
"""

import os
import sys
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
CHECKSUM_METHOD = os.environ.get("CHECKSUM_METHOD", "none").lower()  # md5, sha1, crc32, none
RECV_BUF = 16 * 1024
REQUEST_TIMEOUT = 300  # seconds

print(f"Starting dataman_server on control:{CONTROL_PORT}, dataman:{DATAMAN_PORT}")


# -------------------- Global objects --------------------
AD = adios2.Adios()
IO_BP = AD.declare_io("bp_reader")  # BP reader IO
sem = threading.BoundedSemaphore(MAX_WORKERS)
executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)

open_files_lock = threading.Lock()
open_files = {}  # path -> fh
writers_lock = threading.Lock()
writers = {}     # stream_name -> persistent DataMan writer object


# -------------------- Utility functions --------------------
def compute_checksum(data: np.ndarray) -> str:
    """Compute checksum based on configured method."""
    if CHECKSUM_METHOD == "crc32":
        return format(zlib.crc32(data.tobytes()) & 0xFFFFFFFF, '08x')
    elif CHECKSUM_METHOD == "md5":
        return hashlib.md5(data.tobytes()).hexdigest()
    elif CHECKSUM_METHOD == "sha1":
        return hashlib.sha1(data.tobytes()).hexdigest()
    else:
        return ""  # none

def safe_open_bp(path: str):
    """Open a BP file for read and cache the handle."""
    with open_files_lock:
        if path in open_files:
            return open_files[path]
        if not os.path.exists(path):
            raise FileNotFoundError(f"BP file not found: {path}")
        fh = IO_BP.open(path, adios2.engine.bindings.Read)
        open_files[path] = fh
        return fh

def close_all_files():
    with open_files_lock:
        for fh in open_files.values():
            try:
                fh.close()
            except Exception:
                pass
        open_files.clear()

def get_writer(stream: str):
    """Get or create persistent DataMan writer for a stream."""
    with writers_lock:
        if stream in writers:
            return writers[stream]
        io = AD.declare_io(f"dataman_{stream}")
        io.set_engine("DataMan")
        io.set_parameters({"IPAddress": "0.0.0.0", "Port": str(DATAMAN_PORT), "Timeout": "5"})
        try:
            writer = io.open(stream, adios2.Mode.Write)
        except Exception as e:
            print(e)
        writers[stream] = writer
        return writer

def close_all_writers():
    with writers_lock:
        for writer in writers.values():
            try:
                writer.Close()
            except Exception:
                pass
        writers.clear()


# -------------------- Request handling --------------------
def validate_request(req):
    """Basic validation for required fields."""
    if not isinstance(req, dict):
        return False, "request must be a dict"
    required = ["stream"]
    if "files" not in req and "file" not in req:
        return False, "must provide 'file' or 'files'"
    for r in required:
        if r not in req:
            return False, f"missing field '{r}'"
    return True, ""

def handle_slice(path: str, variable: str, start: list, count: list, stream: str, seqnum: int):
    """Read a slice from a BP file and write a DataMan step."""
    try:
        # Open BP file
        fh = safe_open_bp(path)
        var = IO_BP.inquire_variable(variable)
        if var is None:
            # Send error step
            writer = get_writer(stream)
            writer.BeginStep()
            meta = {"status":"error", "message":f"variable {variable} not found", "sequence": seqnum}
            mv = writer.DefineVariable("meta", json.dumps(meta), [])
            writer.Put(mv, json.dumps(meta))
            writer.EndStep()
            return False
        # Bounds check
        shape = var.shape()
        if len(shape) != len(start) or len(shape) != len(count):
            raise ValueError(f"shape mismatch: var has {len(shape)} dims, request has {len(start)}")
        for dim, (s, c, dimlen) in enumerate(zip(start, count, shape)):
            if s < 0 or c <= 0 or (s + c) > dimlen:
                raise ValueError(f"out of bounds on dim {dim}: start {s} count {c} dimlen {dimlen}")
        var.set_selection([start, count])
        data = np.zeros(tuple(shape), dtype=np.float64)
        fh.get(var, data)
        fh.perform_gets()

        # Compute checksum
        checksum = compute_checksum(data)
        # Persistent writer
        writer = get_writer(stream)
        # Handshake step if seqnum==0
        if seqnum == 0:
            writer.BeginStep()
            meta_handshake = {
                "status":"ready",
                "variable":variable,
                "shape":list(data.shape),
                "dtype":str(data.dtype),
                "sequence":seqnum,
                "checksum":checksum
            }
            mv = writer.DefineVariable("meta", json.dumps(meta_handshake), [])
            writer.Put(mv, json.dumps(meta_handshake))
            writer.EndStep()
        # Actual data step
        writer.BeginStep()
        wvar = writer.DefineVariable("payload", data, [])
        writer.Put(wvar, data)
        meta_step = {
            "status":"ok",
            "variable":variable,
            "sequence":seqnum,
            "shape":list(data.shape),
            "dtype":str(data.dtype),
            "checksum":checksum
        }
        mv = writer.DefineVariable("meta", json.dumps(meta_step), [])
        writer.Put(mv, json.dumps(meta_step))
        writer.EndStep()
        return True
    except Exception as e:
        # Send error step
        try:
            writer = get_writer(stream)
            writer.BeginStep()
            meta_err = {"status":"error","message":str(e),"sequence":seqnum}
            mv = writer.DefineVariable("meta", json.dumps(meta_err), [])
            writer.Put(mv, json.dumps(meta_err))
            writer.EndStep()
        except Exception:
            pass
        return False

def handle_request(req):
    """Process a full request with batch files/timesteps."""
    try:
        valid, msg = validate_request(req)
        if not valid:
            return {"status":"error","msg":msg}
        stream = req["stream"]
        seqnum = 0
        if "file" in req:
            files = [req["file"]]
            starts = [req.get("start",[])]
            counts = [req.get("count",[])]
        else:
            files = req["files"]
            starts = req.get("starts",[[]]*len(files))
            counts = req.get("counts",[[]]*len(files))
        variables = req.get("variables",[None]*len(files))
        for i, file_path in enumerate(files):
            var = variables[i] if variables[i] else req.get("variable")
            start = starts[i] if starts[i] else []
            count = counts[i] if counts[i] else []
            success = handle_slice(file_path, var, start, count, stream, seqnum)
            seqnum += 1
        return {"status":"ok","msg":"slices written"}
    except Exception as e:
        return {"status":"error","msg":str(e)}


# -------------------- Control TCP listener --------------------
def handle_control_connection(conn, addr):
    acquired = sem.acquire(timeout=10)
    if not acquired:
        try:
            resp = {"status":"error","msg":"server busy"}
            conn.sendall((json.dumps(resp)+"\n").encode("utf-8"))
        except Exception:
            pass
        conn.close()
        return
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
        s = data.decode("utf-8").strip()
        if not s:
            raise ValueError("empty request")
        req = json.loads(s)
        future = executor.submit(handle_request, req)
        try:
            result = future.result(timeout=REQUEST_TIMEOUT)
            conn.sendall((json.dumps(result)+"\n").encode("utf-8"))
        except TimeoutError:
            future.cancel()
            resp = {"status":"error","msg":"request timed out"}
            conn.sendall((json.dumps(resp)+"\n").encode("utf-8"))
        except Exception as e:
            resp = {"status":"error","msg":str(e)}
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
        close_all_files()
        close_all_writers()

def set_checksum_method(method: str):
    """Set global checksum method dynamically."""
    global CHECKSUM_METHOD
    if method.lower() in ["crc32","md5","sha1","none"]:
        CHECKSUM_METHOD = method.lower()
    else:
        raise ValueError("Invalid checksum method, choose crc32, md5, sha1, none")

if __name__ == "__main__":
    try:
        control_listener()
        stream = "client-" + uuid.uuid4().hex[:12]
        tmp = handle_slice('E:\\circ_es_tf_normp_turb\\xgc.f3d.01000.bp', 'e_den', list([0,0]), list([1,73908]), stream, 0)
        print(tmp)
    except KeyboardInterrupt:
        print("Shutting down")
        close_all_files()
        close_all_writers()
        executor.shutdown(wait=True)