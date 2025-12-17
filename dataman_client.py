"""
dataman_client.py : sends request for BP file metadata and data from a remote disk and receives server's response using the DataMan protocol

Written in coordination with ChatGPT, which recommended the approach and provided template code, which was reviewed by the author
Author: Tom Gade, University of Minnesota
Date: 04 Dec 2025
"""
from asyncio import timeout

import re
import os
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
STREAM_UUID = "client-" + uuid.uuid4().hex[:12]

def safe_close(ad: adios2.Adios, io: adios2.IO, eng: adios2.Engine):
    try:
        eng.close()
        ad.remove_io(io._name)
    except Exception as e:
        print("dataman_client:safe_close:  Failure to close adios objects")

    return ad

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
    io.set_parameters({"IPAddress": server_host,
                       "Port": str(DATAMAN_PORT),
                       "Timeout": str(5.0)})
    time.sleep(2.0)  # TODO: this is not a great way to ensure sync - allow server to open writer first - but reader won't return on timeout
    reader = io.open(stream_name, adios2.Mode.Read)
    results = []

    for _ in range(num_steps):  # num_steps is equal to len(variables) - each variable requested is only one timestep
        start_time = time.time()
        while True:
            s = reader.begin_step()
            if s == adios2.StepStatus.OK:
                meta_var = io.inquire_variable("meta")
                payload_var = io.inquire_variable("payload")
                if meta_var is not None:
                    meta = reader.get(meta_var)
                    meta = json.loads(meta)
                if payload_var is not None and meta_var is not None and meta["status"] == "ok":
                    if payload_var.type() != 'string':
                        data = np.zeros(payload_var.shape(), meta.dtype)
                        reader.get(payload_var, data)
                    else:
                        data = reader.get(payload_var)

                reader.end_step()
                if meta_var is not None and meta["status"] != "ok":
                    ad = safe_close(ad, io, reader)
                    raise RuntimeError('dataman_client:receive_dataman_stream:  ', meta["message"])

                # verify checksum
                if "checksum" in meta and meta["checksum"] != "":
                    ok = verify_checksum(data, meta["checksum"], checksum_method)
                    if not ok:
                        ad = safe_close(ad, io, reader)
                        raise RuntimeError("dataman_client:receive_dataman_stream:  Checksum mismatch")
                results.append((meta, data))
                break
            elif s == adios2.StepStatus.NotReady:
                if (time.time() - start_time) > timeout:
                    ad = safe_close(ad, io, reader)
                    raise TimeoutError("dataman_client:receive_dataman_stream:  Timeout waiting for DataMan step")
            else:
                ad = safe_close(ad, io, reader)
                raise RuntimeError("dataman_client:receive_dataman_stream:  StepStatus error")
    ad = safe_close(ad, io, reader)
    return results

def request_files_data(server_host, files, variables, starts=None, counts=None, timeout=30.0, checksum_method=DEFAULT_CKSUM, cast_to=""):
    # TODO: logging of requests and acks (just write to stdout?  rely on server just writing to stdout, then can use docker logs?)
    try:
        # ---- Step 1: Sanitize / check inputs ----
        if not isinstance(server_host, str):
            raise TypeError("dataman_client:request_files_data:  server_host must be a string")
        if not isinstance(files, str) and not isinstance(files, list):
            raise TypeError("dataman_client:request_files_data:  files must be either a filename string or a list of filename strings")
        if not isinstance(variables, str) and not isinstance(variables, list):
            raise TypeError("dataman_client:request_files_data:  variables must be either a string or a list of variable strings")

        if isinstance(variables, str):
            variables = [variables]
        if not (starts is None and counts is None) and (not len(variables) == len(starts) or not len(starts) == len(counts)):
            raise ValueError("dataman_client:request_files_data:  if either starts or counts is specified then starts, counts, AND variables must be a list of the same length")

        if type(files) == str:
            files = [files]

        # ---- Step 2: allocate memory, form request for each file ----
        is_timestep = True   # if is_timestep, we form 3D np.ndarrays to store data in.  Otherwise, it's just a dictionary indexed by filename
        for file in files:
            is_timestep = is_timestep and bool(re.fullmatch(r"xgc\.[^.]+\.\d{5}\.bp", os.path.basename(file)))

        data = {}
        stream = STREAM_UUID    # stream unique ID is associated with a server-side DataMan writer object which is destroyed after all data is received
        for it, file in zip(range(len(files)), files):
            if not isinstance(file, str):
                raise TypeError("dataman_client:request_files_data:  Request error: file must be a string")
            if not isinstance(variables, list) and not isinstance(variables, str):
                raise TypeError("dataman_client:request_files_data:  Request error: variables must be a list or string")

            request = {"stream": stream}

            request["file"] = file
            request["variables"] = variables
            if starts: request["start"] = starts
            if counts: request["count"] = counts
            request["checksum"] = checksum_method
            if cast_to: request["cast_to"] = cast_to

            ack = send_control_request(server_host, request, timeout=timeout)
            if ack.get("status") != "ok":
                raise RuntimeError("dataman_client:request_files_data:  Server error: "+ack.get("msg","<no msg>"))

            num_steps = len(variables)

            # ---- Step 3: receive DataMan steps - returns list of tuples stepdata[var_idx] = (meta: str, payload: np.array) ----
            stepdata = receive_dataman_stream(server_host, stream, num_steps, checksum_method=checksum_method, timeout=timeout)
            if is_timestep:  # For now, there is 1 step per variable, with server failure if more is required, so stepdata is a list that's 1 element long per variable
                for iv, var in zip(range(len(variables)), variables):
                    if var not in data:
                        shp = stepdata[iv][1].shape
                        shp = (shp + (1,)) if len(shp) == 1 else shp  # guarantee two dims so below appends a third dim - output_dim == 3 always
                        data[var] = np.zeros(shp + (len(files),), stepdata[iv][1].dtype) # if server fails to cast properly, still returns whatever is sent
                        data["meta_"+var] = []

                    if stepdata[iv][0]["variable"] != var:
                        raise RuntimeError("dataman_client:request_files_data:  Variable name mismatch")

                    data[var][:, :, it] = stepdata[iv][1]      # np array - server does casting, so we don't have to cast to cast_to here
                    data["meta_"+var].append(stepdata[iv][0])  # list
            else:  # make dict of dicts
                if file not in data:
                    data[file] = {}
                for iv, var in zip(range(len(variables)), variables):
                    data[file][var] = stepdata[iv][1]
                    data[file]["meta_"+var].append(stepdata[iv][0])

        # send request to close writer - we're done here
        end_req = {"stream": stream,
                   "file": "none",
                   "variables": "close_stream"}
        send_control_request(server_host, end_req, timeout=timeout)

    except Exception as e:
        print("dataman_client:request_files_data:  ADIOS DataMan Reader request error:  ", e)
        data = {"data": [0], "msg": "failed.  Check stdout"}

    return data

def request_files_metadata(server_host, files, timeout=30.0, checksum_method=DEFAULT_CKSUM):
    try:
        data = {}
        stream = STREAM_UUID
        for file in files:
            request = {"stream": stream}
            request["file"] = file
            request["variables"] = ["file_metadata"]
            request["checksum"] = checksum_method

            ack = send_control_request(server_host, request, timeout=timeout)
            if ack.get("status") != "ok":
                raise RuntimeError("dataman_client:request_files_metadata:  Server error: " + ack.get("msg", "<no msg>"))

            filedata = receive_dataman_stream(server_host, stream, 1, checksum_method=checksum_method, timeout=timeout)["meta"]

            for key, _ in filedata.items():
                filedata[key]['AvailableStepsCount'] = int(filedata[key]['AvailableStepsCount'])
                filedata[key]['Shape'] = [int(item.strip()) for item in filedata[key]['Shape'].split(',')]
                filedata[key]['SingleValue'] = bool(filedata[key]['SingleValue'])
                if filedata[key]['Type'] == 'double':
                    filedata[key]['Max'] = float(filedata[key]['Max'])
                    filedata[key]['Min'] = float(filedata[key]['Min'])
                elif filedata[key]['Type'] == 'int32_t':
                    filedata[key]['Max'] = int(filedata[key]['Max'])
                    filedata[key]['Min'] = int(filedata[key]['Min'])

            data[file] = filedata

        # send request to close writer - we're done here
        end_req = {"stream": stream,
                   "file": "none",
                   "variables": "close_stream"}
        send_control_request(server_host, end_req, timeout=timeout)

        return data

    except Exception as e:
        print("dataman_client:request_files_metadata:  ADIOS DataMan Reader request error:  ", e)
        return {"data": [0], "msg": "failed.  Check stdout"}


# For debugging, remove later
if __name__ == "__main__":
    try:
        tmp = request_files_data('127.0.0.1', ['E:\\circ_es_tf_normp_turb\\xgc.f3d.01000.bp'], ['e_den'], [[0,0]], [[1,73908]], 300)
        print(tmp)
    except KeyboardInterrupt:
        print("Shutting down")