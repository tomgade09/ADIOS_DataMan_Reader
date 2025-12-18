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

CONTROL_PORT = int(os.environ.get("DATAMAN_CONTROL_PORT", 50001))
DATAMAN_PORT = int(os.environ.get("DATAMAN_PORT", 50002))
DEFAULT_CKSUM = "none"
STREAM_UUID = "client-" + uuid.uuid4().hex[:12]
RECV_BUF = 16 * 1024
DEBUG = False

def safe_close(ad: adios2.Adios, io: adios2.IO, eng: adios2.Engine):
    try:
        eng.close()
        ad.remove_io(io._name)
        io = None
        eng = None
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
        chunk = s.recv(RECV_BUF)
        if not chunk:
            break
        resp += chunk
        if b"\n" in resp:
            break
    s.close()
    return json.loads(resp.decode("utf-8").strip())

def inquire_var_with_timeout(io: adios2.IO, varname: str, timeout: float = 1.0):
    var = io.inquire_variable(varname)
    if var is None:
        t0 = time.time()
        while var is None:
            time.sleep(0.05)
            var = io.inquire_variable(varname)
            if time.time() - t0 > timeout:
                #raise RuntimeError(f"dataman_server:inquire_var_with_timeout:  Timeout ({timeout} s) reached for variable {varname}")
                break

    return var

def read_from_stream(io: adios2.IO, server_host: str, varnames: list = None, timeout=10.0):
    io.set_engine("DataMan")
    io.set_parameters({"IPAddress": server_host, "Port": str(DATAMAN_PORT), "Timeout": "5"})

    data = {}
    try:
        with adios2.Stream(io, io._name, "r") as stream:
            for _ in stream.steps():
                varmeta = inquire_var_with_timeout(io, "meta", timeout)
                meta = json.loads(stream.read("meta")) if varmeta is not None else None
                data["meta"] = meta

                for varname in varnames:
                    var = inquire_var_with_timeout(io, varname, timeout) if varname is not None else None

                    if var is not None:
                        shape = var.shape()
                        if DEBUG:
                            print(f"dataman_client:read_from_stream:  Reading variable: {varname} from stream, shape: {shape}")
                    data[varname] = stream.read(var) if var is not None else []

        return data
    except Exception as e:
        print(e)

def request_file_data(ad, stream, server_host, file, variables, start = None, count = None, timeout=30.0, checksum_method=DEFAULT_CKSUM, cast_to=None):
    io = ad.declare_io(stream)

    if not isinstance(file, str):
        raise TypeError("dataman_client:request_files_data:  Request error: file must be a string")
    if not isinstance(variables, list) and variables is not None:
        raise TypeError("dataman_client:request_files_data:  Request error: variables must be a list or string")

    request = {"stream": stream}

    request["file"] = file
    request["variables"] = variables
    if start: request["start"] = start
    if count: request["count"] = count
    request["checksum"] = checksum_method
    if cast_to: request["cast_to"] = cast_to

    try:
        ack = send_control_request(server_host, request, timeout=timeout)
        if ack.get("status") != "ok":
            raise RuntimeError("dataman_client:request_files_data:  Server error: " + ack.get("msg", "<no msg>"))
    except Exception as e:
        print(e)

    # ---- Receive Variables over Dataman ----
    vardata = read_from_stream(io, server_host, variables)

    ad.remove_io(io._name)

    return vardata

def request_files_data(server_host, files, variables, starts=None, counts=None, timeout=30.0, checksum_method=DEFAULT_CKSUM, cast_to=None):
    try:
        # ---- Step 1: Sanitize / check inputs ----
        if not isinstance(server_host, str):
            raise TypeError("dataman_client:request_files_data:  server_host must be a string")
        if not isinstance(files, str) and not isinstance(files, list):
            raise TypeError("dataman_client:request_files_data:  files must be either a filename string or a list of filename strings")
        if not isinstance(variables, str) and not isinstance(variables, list):
            raise TypeError("dataman_client:request_files_data:  variables must be either a string or a list of variable strings")

        if isinstance(files, str):
            files = files.split(',')            # side effect of split is to create a list (of len 1 if the char isn't in the string)
        if isinstance(variables, str):
            variables = variables.split(",")
        if variables == ['']:
            file_meta = request_files_metadata(server_host, files)
            variables = []
            for ifm in range(len(files)):
                variables.append(list(file_meta[files[ifm]].keys()))
        if isinstance(variables[0], str):       # Needs to be in indexable list with len(variables) == len(files)
            variables = [variables]*len(files)

        if not (starts is None and counts is None) and (not len(variables) == len(starts) or not len(starts) == len(counts)):
            raise ValueError("dataman_client:request_files_data:  if either starts or counts is specified then starts, counts, AND variables must be a list of the same length")

        is_timestep = 0  # if is_timestep, we form 3D np.ndarrays to store data in.  Otherwise, it's just a dictionary indexed by filename
        file_type = ""
        for file in files:
            is_timestep += bool(re.fullmatch(r"xgc\.[^.]+\.\d{5}\.bp", os.path.basename(file)))
            if is_timestep:
                ft = os.path.basename(file).split('.')[1]
                file_type = ft if file_type == "" else file_type
                if ft != file_type:
                    raise ValueError("dataman_client:request_files_data:  All timestep files must be of same type (3d, f3d, 2d, fsourcediag, etc)")
        if is_timestep > 0 and is_timestep != len(files):       # Need to be able to count on handling files consistently
            raise ValueError("dataman_client:request_files_data:  If any timestep files are specified (e.g. xgc.*.XXXXX.bp), all files must be timesteps.  Put other files in other requests")

        # ---- Step 2: Request each file's variable data from server ----
        stream = STREAM_UUID  # stream unique ID is associated with a server-side DataMan writer object which is destroyed after all data is received
        ad = adios2.Adios()

        data = {}
        for it, file in zip(range(len(files)), files):
            vardata = request_file_data(ad, stream, server_host, file, variables[it], starts, counts, timeout, checksum_method, cast_to)

            if is_timestep > 0:  # 1 step per variable with server failure if more is required, so vardata is a list that's 1 element long per variable
                if "meta" not in data:
                    data["meta"] = []
                data["meta"].append(vardata["meta"])  # list

                for var in variables[it]:
                    if var not in data:
                        shp = vardata[var].shape
                        shp = (shp + (1,)) if len(shp) == 1 else shp  # guarantee two dims so below appends a third dim - output_dim == 3 always
                        shp = shp[0:2] + (len(files),)                # np arrays usually come back with 3 dims - and the third dim == 1
                        data[var] = np.zeros(shp, vardata[var].dtype) # if server fails to cast properly, still returns whatever is sent

                    if vardata[var].shape[2] > 1:
                        raise ValueError("dataman_server:request_files_data:  stream returned data's (corresponding to one timestep file) 3rd dim (reserved for timesteps) is > 1")
                    data[var][:, :, it] = vardata[var][:,:,0]      # np array - server does casting, so we don't have to cast to cast_to here
            else:  # make dict of dicts
                data[file] = vardata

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

            filedata = ack.get("message")

            try:
                for key, _ in filedata.items():
                    filedata[key]['AvailableStepsCount'] = int(filedata[key]['AvailableStepsCount'])
                    filedata[key]['SingleValue'] = bool(filedata[key]['SingleValue'])
                    if not filedata[key]['SingleValue']:
                        filedata[key]['Shape'] = [int(item.strip()) for item in filedata[key]['Shape'].split(',')]
                    else:
                        filedata[key]['Shape'] = [1,]
                    if filedata[key]['Type'] == 'double':
                        filedata[key]['Max'] = float(filedata[key]['Max'])
                        filedata[key]['Min'] = float(filedata[key]['Min'])
                    elif filedata[key]['Type'] == 'int32_t':
                        filedata[key]['Max'] = int(filedata[key]['Max'])
                        filedata[key]['Min'] = int(filedata[key]['Min'])
            except Exception as e:
                print(e)

            data[file] = filedata

        return data

    except Exception as e:
        print("dataman_client:request_files_metadata:  ADIOS DataMan Reader request error:  ", e)
        return {"data": [0], "msg": "failed.  Check stdout"}


# For debugging, remove later
if __name__ == "__main__":
    try:
        tmp = request_files_data('127.0.0.1', ['E:\\circ_es_tf_normp_turb\\xgc.f3d.01000.bp', 'E:\\circ_es_tf_normp_turb\\xgc.f3d.01002.bp', 'E:\\circ_es_tf_normp_turb\\xgc.f3d.01004.bp'], ['e_den','i_den'], None, None, 300)
        print(tmp)
    except KeyboardInterrupt:
        print("Shutting down")