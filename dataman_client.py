"""
dataman_client.py : sends request for BP file metadata and data from a remote disk and receives server's response using the DataMan protocol

Author: Tom Gade, University of Minnesota
Date: 04 Dec 2025
"""

import re
import os
import adios2
import socket
import json
import uuid
import time
import traceback
import numpy as np
from numbers import Number
from typing import Union

from Log import ADIOSDataManLog
from dataman_server import receive_control_signal, send_control_signal, compute_checksum, VERSION as SERVER_VERSION, STREAM_METADATA

CONTROL_PORT = int(os.environ.get("DATAMAN_CONTROL_PORT", 50001))
DATAMAN_PORT = int(os.environ.get("DATAMAN_PORT", 50002))
DATAMAN_TIMEOUT = "30.0"
DEFAULT_CKSUM = "none"
STREAM_UUID = "client-" + uuid.uuid4().hex[:12]
RECV_BUF = 16 * 1024
DATAMAN_BUF = 1024000000
DEBUG = False

VERSION = "pre 2.0 branch cache reads and send"    # Need a way to check versions - since server functions are imported

log = ADIOSDataManLog(time.time(), "ADIOS2 DataMan Server", DEBUG)

#
# ---------------- Utility Functions ----------------
#
# Imported from dataman_server.py:
# Functions:
#     - TO BE REMOVED - append_text_to_exception(text: str,e: Exception) -> Exception
#     - receive_control_signal(conn: socket.socket, timeout: float = 10.0) -> dict
#     - send_control_signal(conn: socket.socket, signal: dict, block_until_ack: bool = True) -> dict
#     - compute_checksum(data: Union[np.ndarray,list], checksum_method: str) -> str
# Global vars:
#     - VERSION as SERVER_VERSION

def verify_checksum(data: Union[np.ndarray,list], server_cksum: str, method: str = DEFAULT_CKSUM) -> bool:
    client_cksum = compute_checksum(data, method)
    log.debug(f"Server checksum: {server_cksum}, client checksum: {client_cksum}")
    if server_cksum != "invalid checksum method specified" and client_cksum != "invalid checksum method specified":
        return client_cksum == server_cksum
    else:  # this else block doesn't say: the data is verified to be wrong - so we simply print a warning and return True
        log.warning(f"Client and/or server was unable to deduce specified checksum algorithm, client cksum {client_cksum}, server cksum {server_cksum}")
        return True

def open_socket_and_connect(server_host: str, timeout: float = 10.0) -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect((server_host, CONTROL_PORT))

    return s

def inquire_var_with_timeout(io: adios2.IO, varname: str, timeout: float = 1.0) -> adios2.Variable:
    slp = 0.05
    var = io.inquire_variable(varname)
    t0 = time.time()
    while var is None:
        retry_count = 0
        time.sleep(slp)
        var = io.inquire_variable(varname)
        retry_count += 1
        if time.time() - t0 > timeout:
            log.error(f"Did not inquire_variable({varname}) successfully within timeout {timeout}s, # retries {retry_count}")
            break   # let caller determine if failure to inquire_variable is a fatal error or not
        log.debug(f"Had to retry inquire_variable({varname}) {retry_count} times, time elapsed {time.time()-t0}s, sleep {slp}s, timeout {timeout}s")

    return var

def read_from_stream(io: adios2.IO, server_host: str, varnames: list = None, timeout=10.0) -> dict:
    log.debug(f"IO {io._name}, server_host {server_host}, varnames {varnames}, timeout {timeout}")

    io.set_engine("DataMan")
    io.set_parameters({"IPAddress": server_host,
                       "Port": str(DATAMAN_PORT),
                       "Timeout": DATAMAN_TIMEOUT,
                       "Threading": "false"})

    data = {}
    with adios2.Stream(io, io._name, "r") as stream:
        for _ in stream.steps():
            varmeta = inquire_var_with_timeout(io, "meta", timeout)
            meta = json.loads(stream.read("meta")) if varmeta is not None else None
            data["meta"] = meta

            for varname in varnames:
                var = inquire_var_with_timeout(io, varname, timeout)

                if var is None:
                    raise RuntimeError(f"Failed to inquire variable {varname} from stream")

                shape = var.shape()
                log.debug(f"Reading variable: {varname} from stream, shape: {shape}")
                data[varname] = stream.read(var)

    return data

def request_file_data(ad: adios2.Adios, stream: str, server_host: str, file: str, variables: list, start: list = None,
                      count: list = None, timeout: float = 10.0, checksum_method: str = DEFAULT_CKSUM, cast_to: str = None) -> dict:
    log.debug(f"server_host: {server_host}, files: {file}, variables: {variables}, starts: {start}, counts: {count}")

    try:
        conn = open_socket_and_connect(server_host, timeout)
        io = ad.declare_io(stream)

        if not isinstance(file, str):
            raise TypeError("Request error: file must be a string")
        if not isinstance(variables, list) and variables is not None:
            raise TypeError("Request error: variables must be a list or string")

        request = {"stream": stream}

        request["files"] = [file]
        request["variables"] = variables
        if start: request["start"] = start
        if count: request["count"] = count
        request["checksum"] = checksum_method
        if cast_to: request["cast_to"] = cast_to

        send_control_signal(conn, request, False)   # Waits for ACK, checks for success

        # ---- Receive Variables over Dataman ----
        filedata = read_from_stream(io, server_host, variables)

        # We have to invert the normal order here - receive overall "ok" from server (verifies server is tracking transmission completed successfully)
        # Then we have to tell the server it's ok to move to next req / close conn - that's the meaning of "ok" here - not that the data is verified good
        ack = receive_control_signal(conn, timeout, False)  # server's final word: did transmission complete?  don't raise, we need to tell server "ok"
        #send_control_signal(conn, {"status":"ok","message":"request complete"}, True)
        if ack.get("status") != "ok":
            raise RuntimeError(f"Overall request error.  Server did not send 'status':'ok' at end of transmission: {ack.get('message')}")
    finally:
        try: ad.remove_io(io._name)    # attempt to remove IO if it has been created
        except: pass
        try: conn.close()
        except: pass

    return filedata

def request_files_data(server_host: str, files: Union[str, list], variables: Union[str, list], starts: list = None, counts: list = None,
                       timeout: float = 10.0, checksum_method: str = DEFAULT_CKSUM, cast_to: str = None) -> dict:
    data = {}

    try:
        log_thread_handle = log.begin_log()
        log.debug(f"server_host: {server_host}, file[0]: {files[0]}, # files: {len(files)}, variables: {variables}, starts: {starts}, counts: {counts}")

        # ---- Step 0: Check that client and server scripts are the same version ----
        assert(VERSION == SERVER_VERSION)  # Check that we have same version of server and client scripts on disk locally
        assert(VERSION == request_server_version(server_host))  # Check that running server reports same version

        # ---- Step 1: Sanitize / check inputs and guard from improper values ----
        if not isinstance(server_host, str):
            raise TypeError("Server_host must be a string")
        if not isinstance(files, str) and not (isinstance(files, list) and isinstance(files[0], str)):
            raise TypeError("Files must be either a filename string or a list of filename strings")
        if not isinstance(variables, str) and not (isinstance(variables, list) and isinstance(variables[0], str)):
            raise TypeError("Variables must be either a string or a (1D) list of variable strings")
        if not (starts is None or (isinstance(starts, list) and (len(starts) == 0 or isinstance(starts[0], Number)))):
            raise TypeError("Starts must be None, an empty list, or a list of number(s)")
        if not (counts is None or (isinstance(counts, list) and (len(counts) == 0 or isinstance(counts[0], Number)))):
            raise TypeError("Counts must be None, an empty list, or a list of number(s)")

        # Valid forms for variables (similar for count and start, just swap 'numeric' in for 'string', strings/CSVs not supported for those):
        #   - "" or []: read all data for all variables in files        (invalid in count and start)
        #   - "var1,var2" : read listed variables from all files   (invalid in count and start)
        #   - ['var1', 'var2'] : conceptually the same as the line above  (only valid form for count and start, or None)
        # Invalid forms for variables:
        #   - [['var1', 'var2'], ['var2', 'var3'], ['var1','var2','var3']] - each file must read the same variables
        #   - [['var1','var2']] - must be list of strings not list of list of strings
        # i.e. only a string or 1D list of strings is valid
        if isinstance(files, str):
            files = files.split(',')            # side effect of split is to create a list (of len 1 if the char isn't in the string)
        elif isinstance(files, list):
            for f in files:
                if "," in f or ";" in f:
                    raise ValueError("File strings in a list must not contain comma separated values - use either CSV or list of filepath strings")
        if files == ['']:
            raise ValueError("Files is empty")
        if isinstance(variables, str):
            variables = variables.split(",")
        if variables == ['']:
            file_meta = request_files_metadata(server_host, files)  # we check below - if multiple files are specified, they have to be timestep type
            variables = list(file_meta[files[0]].keys())

        if isinstance(starts,list) and len(starts) == 0:
            starts = None
        if isinstance(counts,list) and len(counts) == 0:
            counts = None
        if checksum_method is None:
            checksum_method = "none"

        f_is_ts = lambda nm : bool(re.fullmatch(r"xgc\.[^.]+\.\d{5}\.bp", os.path.basename(nm)))
        f_ftype = lambda nm : os.path.basename(nm).split('.')[1]

        is_timestep = f_is_ts(files[0])  # if is_timestep, we form 3D np.ndarrays to store data in.  Otherwise, server returns just a dictionary indexed by filename
        file_type = f_ftype(files[0]) if is_timestep else ""
        for file in files:
            if is_timestep != f_is_ts(file) or not is_timestep:  # need to be able to count on handling files consistently - variables need to be the same between all handled files
                raise ValueError("If multiple files are specified, all files must be timesteps (e.g. xgc.*.XXXXX.bp).  Put other files in other requests")
            if is_timestep and f_ftype(file) != file_type:
                    raise ValueError("All timestep files must be of same type (3d, f3d, 2d, fsourcediag, etc)")

        # ---- Step 2: Request each file's variable data from server ----
        stream = STREAM_UUID  # stream unique ID is associated with a server-side DataMan writer object which is destroyed after all data is received
        ad = adios2.Adios()

        for it, file in zip(range(len(files)), files):
            log.debug(f"File {it}: {file}")

            filedata = request_file_data(ad, stream, server_host, file, variables, starts, counts, timeout, checksum_method, cast_to)

            if is_timestep:  # 1 step per variable with server failure if more is required, so vardata is a list that's 1 element long per variable
                if "meta" not in data:
                    data["meta"] = []
                if "meta" in filedata:     # Sometimes this can fail for some reason - synchronization issue?
                    data["meta"].append(filedata["meta"])  # list
                else:
                    data["meta"].append({"status":"failed","msg":f"stream did not receive meta for this file {file}"})

                for var in variables:
                    if var not in data:
                        shp = filedata[var].shape
                        shp = (shp + (1,)) if len(shp) == 1 else shp  # guarantee two dims so below appends a third dim - output_dim == 3 always
                        shp = shp[0:2] + (len(files),)                # np arrays usually come back with 3 dims - and the third dim == 1
                        data[var] = np.zeros(shp, filedata[var].dtype) # if server fails to cast properly, still returns whatever is sent

                    if var not in filedata:
                        log.error(f"Varname {var} not in filedata, keys: {filedata.keys()}")

                    if filedata[var].shape[2] > 1:
                        raise ValueError("Stream returned data's (corresponding to one timestep file) 3rd dim (reserved for timesteps) is > 1")
                    data[var][:, :, it] = filedata[var][:,:,0]      # np array - server does casting, so we don't have to cast to cast_to here
            else:  # make dict of dicts
                data[file] = filedata

    except Exception as e:  # No matter what, we need to return something
        log.exception(f"{type(e).__name__}({e})")
        traceback.print_exc()
        data = {"status":"error", "message":f"dataman_client : request_files_data : Failure to get data, exception: {type(e).__name__},({e})"}
    finally:
        try: log.end_log(log_thread_handle)
        except: pass

    return data

def request_stream_metadata(server_host: str, stream_var: str, timeout: float = 10.0) -> str:
    data = ""
    try:
        log_thread_handle = log.begin_log()
        log.debug(f"server_host: {server_host}, stream_var: {stream_var}, timeout: {timeout}")

        assert(VERSION == SERVER_VERSION)  # Check that we have same version of server and client scripts on disk locally
        if not stream_var == "server_version":  # Avoid an infinite recursion bug
            assert(VERSION == request_server_version(server_host))  # Check that running server reports same version

        if stream_var not in STREAM_METADATA:
            raise ValueError(f"ERROR:  dataman_client : request_files_data : requested stream metadata variable is not a valid option: {stream_var}, options: {STREAM_METADATA}")

        stream = STREAM_UUID
        request = {}
        request["stream"] = stream
        request["files"] = "dummy.bp"
        request["variables"] = [stream_var]    # STREAM_METADATA = ["base_folder","dataman_port","dataman_bufsize","dataman_timeout","server_version","shutdown_server","switch_debug"]
        if stream_var == "switch_debug":
            request["debug"] = DEBUG

        s = open_socket_and_connect(server_host)
        ret = send_control_signal(s, request, False)

        data = ret.get("message")    # message is expected to be a string

        if stream_var == "server_version":   # Since we had to skip the check above for "server_version" request
            assert(VERSION == data)
    except Exception as e:
        log.exception(f"{type(e).__name__}({e})")
        traceback.print_exc()
    finally:
        try: log.end_log(log_thread_handle)
        except: pass
        try: s.close()
        except: pass

    return data

def request_files_metadata(server_host: str, files: list, timeout: float = 10.0) -> dict:
    data = {}

    try:
        log_thread_handle = log.begin_log()
        log.debug(f"server_host: {server_host}, files: {files}, timeout: {timeout}")

        assert(VERSION == SERVER_VERSION)  # Check that we have same version of server and client scripts on disk locally
        assert(VERSION == request_server_version(server_host))  # Check that running server reports same version

        stream = STREAM_UUID
        for file in files:
            request = {}
            request["stream"] = stream
            request["files"] = [file]
            request["variables"] = ["file_metadata"]

            s = open_socket_and_connect(server_host, timeout)    # need to open socket for each file requested
            ret = send_control_signal(s, request, False)

            filedata = ret.get("message")

            try:  # Overwrite string values with cast values, where appropriate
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
                log.exception(str(e))   # Not fatal if fail - string / other type can still return - have the caller deal with it

            data[file] = filedata

            s.close()
    except Exception as e:
        log.exception(f"{type(e).__name__}({e})")
        traceback.print_exc()
        data = {"status": "error", "message": f"dataman_client : request_files_data : Failure to get data, exception: {type(e).__name__},({e})"}
    finally:
        try: log.end_log(log_thread_handle)
        except: pass
        try: s.close()
        except: pass

    return data   # Returns to caller - isn't sent as a control signal

def request_base_folder(server_host: str, timeout: float = 10.0) -> str:
    return request_stream_metadata(server_host, "base_folder", timeout)

def request_dataman_port(server_host: str, timeout: float = 10.0) -> str:
    return request_stream_metadata(server_host, "dataman_port", timeout)

def request_dataman_bufsize(server_host: str, timeout: float = 10.0) -> str:
    return request_stream_metadata(server_host, "dataman_bufsize", timeout)

def request_dataman_timeout(server_host: str, timeout: float = 10.0) -> str:
    return request_stream_metadata(server_host, "dataman_timeout", timeout)

def request_server_version(server_host: str, timeout: float = 10.0) -> str:
    return request_stream_metadata(server_host, "server_version", timeout)

def shutdown_server(server_host: str, timeout: float = 10.0) -> str:
    return request_stream_metadata(server_host, "shutdown_server", timeout)

def debug_message_switch(server_host: str, debug: bool = True, timeout: float = 10.0) -> str:
    global DEBUG
    DEBUG = debug
    log.set_debug(DEBUG)
    ack = request_stream_metadata(server_host, "switch_debug", timeout)  # ack contains value of DEBUG global on server
    return ack

def get_filename_from_int_list(prefix: str, int_list: list, postfix: str) -> list:
    return [(prefix + f"{n:05d}" + postfix) for n in int_list]


# For debugging, remove later
if __name__ == "__main__":
    try:
        #print(request_server_version('10.4.57.16'))
        #print(request_dataman_port('10.4.57.16'))
        #print(request_dataman_timeout('10.4.57.16'))
        #print(request_dataman_bufsize('10.4.57.16'))
        #print(debug_message_switch('10.4.57.16'))
        #debug_message_switch('10.4.57.16')
        #files = get_filename_from_int_list("/datasets/circ_es_tf_rmp_turb_original_run/xgc.f3d.", list(range(2, 2000, 2)), ".bp")
        #tmp = request_files_data('10.4.57.16', files, ['e_den', 'i_den'], [0, 0], [32, 73908], 10, cast_to='float')
        #tmp = request_files_data('10.4.57.16', ['/datasets/circ_es_tf_rmp_turb_original_run/xgc.f3d.01000.bp', '/datasets/circ_es_tf_rmp_turb_original_run/xgc.f3d.01002.bp', '/datasets/circ_es_tf_rmp_turb_original_run/xgc.f3d.01004.bp'], ['e_den', 'i_den'], [0,0], [32,73908], 10, cast_to='float')
        debug_message_switch('127.0.0.1')
        tmp = request_files_data('127.0.0.1', ['E:\\circ_es_tf_rmp_turb\\xgc.f3d.01000.bp','E:\\circ_es_tf_rmp_turb\\xgc.f3d.01002.bp','E:\\circ_es_tf_rmp_turb\\xgc.f3d.01004.bp'],['e_den', 'i_den'], [0, 0], [32, 73908], 10, cast_to='float')
        print(tmp)
    except KeyboardInterrupt:
        print("Shutting down")