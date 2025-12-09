"""
dataman_client.py : sends request for BP file metadata and data from a remote disk and receive's server's response using the DataMan protocol

Written in coordination with ChatGPT, which recommended the approach and provided template code, which was reviewed by the author
Author: Tom Gade, University of Minnesota
Date: 04 Dec 2025
"""

import adios2
import socket
import json
import uuid
import time
import zlib
import hashlib
import numpy as np

CONTROL_PORT = 50001
DATAMAN_PORT = 50002
DEFAULT_CKSUM = "none"

def verify_checksum(data: np.ndarray, checksum: str, method=DEFAULT_CKSUM):
    if not checksum:
        return True
    if method=="crc32":
        return format(zlib.crc32(data.tobytes()) & 0xFFFFFFFF,'08x') == checksum
    elif method=="md5":
        return hashlib.md5(data.tobytes()).hexdigest() == checksum
    elif method=="sha1":
        return hashlib.sha1(data.tobytes()).hexdigest() == checksum
    return True

def send_control_request(server_host, request, timeout=10.0):
    data = (json.dumps(request)+"\n").encode("utf-8")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect((server_host, CONTROL_PORT))
    s.sendall(data)
    resp = b""
    while True:
        chunk = s.recv(4096)
        if not chunk:
            break
        resp += chunk
        if b"\n" in chunk:
            break
    s.close()
    return json.loads(resp.decode("utf-8").strip())

def receive_dataman_stream(server_host, stream_name, num_steps, checksum_method=DEFAULT_CKSUM, timeout=15.0):
    ad = adios2.Adios()
    io = ad.declare_io("reader_" + stream_name)
    io.set_engine("DataMan")
    io.set_parameters({"IPAddress": server_host, "Port": str(DATAMAN_PORT)})
    reader = io.open(stream_name, adios2.Mode.Read)
    results = []
    for _ in range(num_steps):
        start_time = time.time()
        while True:
            s = reader.begin_step(timeoutSeconds=1.0)
            if s == adios2.StepStatus.OK:
                meta_var = io.inquire_variable("meta")
                payload_var = io.inquire_variable("payload")
                meta = reader.Get(meta_var)
                data = reader.Get(payload_var)
                reader.EndStep()
                # parse JSON meta
                try:
                    meta = json.loads(meta)
                except Exception:
                    pass
                # verify checksum
                if "checksum" in meta:
                    ok = verify_checksum(data, meta["checksum"], checksum_method)
                    if not ok:
                        raise RuntimeError("Checksum mismatch")
                results.append((meta, data))
                break
            elif s == adios2.StepStatus.NotReady:
                if (time.time() - start_time) > timeout:
                    reader.close()
                    raise TimeoutError("timeout waiting for DataMan step")
            else:
                reader.close()
                raise RuntimeError("StepStatus error")
    reader.close()
    return results

def request_slices(server_host, files, variables, starts=None, counts=None, timeout=30.0, checksum_method=DEFAULT_CKSUM):
    stream = "client-" + uuid.uuid4().hex[:12]
    request = {"stream": stream}
    if len(files)==1:
        request["file"] = files[0]
        request["variable"] = variables[0]
        if starts: request["start"] = starts
        if counts: request["count"] = counts
        num_steps = 1
    else:
        request["files"] = files
        request["variables"] = variables
        if starts: request["starts"] = starts
        if counts: request["counts"] = counts
        num_steps = len(files)
    resp = send_control_request(server_host, request, timeout=timeout)
    if resp.get("status") != "ok":
        raise RuntimeError("Server error: "+resp.get("msg","<no msg>"))
    # receive DataMan steps
    results = receive_dataman_stream(server_host, stream, num_steps, checksum_method=checksum_method, timeout=timeout)
    return results



# For debugging, remove later
if __name__ == "__main__":
    try:
        tmp = request_slices('127.0.0.1', ['E:\\circ_es_tf_normp_turb\\xgc.f3d.01000.bp'], ['e_den'], [0,0], [1,73908], 300)
        print(tmp)
    except KeyboardInterrupt:
        print("Shutting down")