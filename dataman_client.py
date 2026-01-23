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
import threading
import traceback
import subprocess
import numpy as np
from numbers import Number
from typing import Union

from Log import ADIOSDataManLog
from dataman_server import receive_control_signal, send_control_signal, compute_checksum, VERSION as SERVER_VERSION, \
    STREAM_METADATA, recv_bytes

CONTROL_PORT = int(os.environ.get("DATAMAN_CONTROL_PORT", 50001))
DATAMAN_PORT = int(os.environ.get("DATAMAN_PORT", 50002))
DATAMAN_TIMEOUT = "120.0"  # Sometimes assembling the chunk takes a little bit, so this is a bit longer
DEFAULT_TIMEOUT = 20.0
DEFAULT_CKSUM = "none"
STREAM_UUID = "client-" + uuid.uuid4().hex[:12]  # This being a global imposes the requirement that these calls not be executed from multiple threads at the same time
RECV_BUF = 16 * 1024
DATAMAN_BUFSIZE = 1024_000_000
DEBUG = False
PERF = False

VERSION = "2.5.1"    # Need a way to check versions - since server functions are imported
#GIT_HASH = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD']).decode('ascii').strip()

log = ADIOSDataManLog(time.time(), "ADIOS2 DataMan Client", DEBUG, PERF)

sock_lock = threading.Lock()   # Lock for socket operations - send/recv - since we use same socket in multiple threads


#
# ---------------- Utility Functions ----------------
#
# Imported from dataman_server.py:
# Functions:
#     - recv_bytes(conn: socket.socket, nbytes: int) -> bytes
#     - receive_control_signal(sock_lock: threading.Lock, conn: socket.socket, raise_on_bad_status: bool = False, timeout: float = DEFAULT_TIMEOUT) -> dict
#     - send_control_signal(sock_lock: threading.Lock, conn: socket.socket, signal: dict, timeout: float = DEFAULT_TIMEOUT) -> dict
#     - compute_checksum(data: Union[np.ndarray,list], checksum_method: str) -> str
# Global vars:
#     - VERSION as SERVER_VERSION

def verify_checksum(data: Union[np.ndarray,list], server_cksum: str, method: str = DEFAULT_CKSUM) -> bool:
    client_cksum = compute_checksum(data, method)
    log.debug("Server checksum: %s, client checksum: %s", server_cksum, client_cksum)
    if server_cksum != "invalid checksum method specified" and client_cksum != "invalid checksum method specified":
        return client_cksum == server_cksum
    else:  # this else block doesn't say: the data is verified to be wrong - so we simply print a warning and return True
        log.warning("Client and/or server was unable to deduce specified checksum algorithm, method %s, client cksum %s, server cksum %s", method, client_cksum, server_cksum)
        return True

def open_socket_and_connect(server_host: str, timeout: float = DEFAULT_TIMEOUT) -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect((server_host, CONTROL_PORT))

    return s

def read_from_stream(s: socket.socket, io: adios2.IO, server_host: str, nfiles: int, varnames: list = None, timeout: float = DEFAULT_TIMEOUT) -> dict:
    log.debug("IO %s, server_host %s, varnames %s, timeout %s", io._name, server_host, varnames, timeout)

    io.set_engine("DataMan")
    io.set_parameters({"IPAddress": server_host,
                       "Port": str(DATAMAN_PORT),
                       "Timeout": DATAMAN_TIMEOUT,
                       "MaxStepBufferSize": str(DATAMAN_BUFSIZE),
                       "Threading": "false"})

    data = {}
    step_idx = -1

    t_dm_sync = time.perf_counter()
    with adios2.Stream(io, io._name, "r") as stream:
        log.debug("Elapsed time: %2.4f s - Time spent waiting for writer", time.perf_counter()-t_dm_sync)
        for _ in stream.steps():
            t_tot = 0
            nbytes = 0
            step_idx += 1

            varmeta = io.inquire_variable("meta")
            meta = json.loads(stream.read(varmeta))
            data[f"meta_step_{step_idx}"] = meta
            status = meta.get("status", "error")
            message = meta.get("message", "no status or message returned")
            chunk_frst = meta["chunk_frst"]
            chunk_last = meta["chunk_last"]
            chunk_size = meta["chunk_size"]    # Included since the last chunk will likely not be full of relevant data - only read the mem that has valid data
            if status != "ok":
                raise RuntimeError(f"{status}: {message}")

            for varname in varnames:
                var = io.inquire_variable(varname)
                if var is None:
                    raise RuntimeError(f"Failed to inquire variable {varname} from stream")

                # Discard last element because that's chunk size, not total size of data
                shape = var.shape()[0:-1] + [nfiles,] if nfiles > 1 else var.shape()
                if varname not in data:    # TODO: need to handle other non-num types - string is the only one I can think of now - maybe it's not an issue
                    np_type = adios2.type_adios_to_numpy(var.type())
                    data[varname] = np.empty(shape, dtype=np_type)
                log.debug("Reading variable: %s from stream, shape: %s, type: %s, step: %d", varname, shape, var.type(), step_idx)

                t0 = time.perf_counter()
                if nfiles > 1:
                    #stream.read_in_buffer(var, data[varname][...,chunk_frst:chunk_last], start=[0]*len(var.shape()), count=var.count()[0:-1]+[chunk_size,])
                    data[varname][...,chunk_frst:chunk_last] = stream.read(var, start=[0]*len(var.shape()), count=var.count()[0:-1]+[chunk_size,])
                else:
                    data[varname][...] = stream.read(var)
                t1 = time.perf_counter()

                t_tot += t1-t0
                nbytes += data[varname][:,:,chunk_frst:chunk_last].nbytes if nfiles > 1 else data[varname].nbytes

            log.perf(t_tot, nbytes, "Read one 'step' of vars from DataMan stream, step: %d", step_idx)

    log.debug("Stream read complete, %d steps read", step_idx)

    return data

def receive_all_files_all_vars(server_host: str, files: list, variables: list, starts: list = [], counts: list = [], checksum_method: str = "none", cast_to: str = None, timeout: float = DEFAULT_TIMEOUT):
    stream = STREAM_UUID  # stream unique ID is associated with a server-side DataMan writer object which is destroyed after all data is received
    ad = adios2.Adios()

    try:
        conn = open_socket_and_connect(server_host, timeout)
        io = ad.declare_io(stream)

        if not isinstance(files, list):
            raise TypeError("Request error: file must be a list")
        if not isinstance(variables, list) and variables is not None:
            raise TypeError("Request error: variables must be a list or string")

        request = {"stream": stream}

        request["files"] = files
        request["variables"] = variables
        if starts: request["start"] = starts
        if counts: request["count"] = counts
        request["checksum"] = checksum_method
        if cast_to: request["cast_to"] = cast_to

        send_control_signal(sock_lock, conn, request)  # Waits for ACK, checks for success
        receive_control_signal(sock_lock, conn, True)

        # ---- Receive Variables over Dataman ----
        filedata = read_from_stream(conn, io, server_host, len(files), variables)

        receive_control_signal(sock_lock, conn, True, timeout)  # server's final word: did transmission complete?  don't raise, we need to tell server "ok"
        # send_control_signal(sock_lock, conn, {"status":"ok","message":"request complete"})

        return filedata
    finally:
        try: ad.remove_io(io._name)  # attempt to remove IO if it has been created
        except: pass
        try: conn.close()
        except: pass


def request_files_data(server_host: str, files: Union[str, list], variables: Union[str, list], starts: list = None, counts: list = None,
                       timeout: float = DEFAULT_TIMEOUT, checksum_method: str = DEFAULT_CKSUM, cast_to: str = None) -> dict:
    data = {}

    try:
        log_thread_handle = log.begin_log()
        log.debug("server_host: %s, file[0]: %s, # files: %s, variables: %s, starts: %s, counts: %s", server_host, files[0], len(files), variables, starts, counts)

        # ---- Step 0: Check that client and server scripts are the same version ----
        assert(VERSION == SERVER_VERSION)  # Check that we have same version of server and client scripts on disk locally
        assert(VERSION == request_server_version(server_host))  # Check that running server reports same version
        sync_dataman_bufsize(server_host, timeout)

        # ---- Step 1: Sanitize / check inputs and guard from improper values ----
        all_is = lambda chklist, chktype: all(isinstance(c,chktype) for c in chklist)
        if not isinstance(server_host, str):
            raise TypeError("Server_host must be an IP address in a string")
        if not (isinstance(files, str) or (isinstance(files, list) and all_is(files, str))):
            raise TypeError("Files must be either a filename string or a list of filename strings")
        if not (isinstance(variables, str) or (isinstance(variables, list) and all_is(variables, str))):
            raise TypeError("Variables must be either a string or a (1D) list of variable strings")
        if not (starts is None or (isinstance(starts, list) and (len(starts) == 0 or all_is(starts, Number)))):
            raise TypeError("Starts must be None, an empty list, or a list of number(s)")
        if not (counts is None or (isinstance(counts, list) and (len(counts) == 0 or all_is(counts, Number)))):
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
            if cast_to is not None and cast_to != '':
                log.warning("cast_to specified (%s), and all variables are being read from files.  Often files may have multiple types of vars (int, float, etc).  This may not be what the caller intended.", cast_to)

        if isinstance(starts,list) and len(starts) == 0:
            starts = None
        if isinstance(counts,list) and len(counts) == 0:
            counts = None
        if checksum_method is None:
            checksum_method = "none"

        f_is_ts = lambda nm : bool(re.fullmatch(r"xgc\.[^.]+\.\d{5}\.bp", os.path.basename(nm)))
        f_ftype = lambda nm, is_ts : os.path.basename(nm).split('.')[1] if is_ts else ""

        is_timestep = f_is_ts(files[0])
        file_type = f_ftype(files[0], is_timestep)
        for file in files:
            if is_timestep != f_is_ts(file):  # need to be able to count on handling files consistently - variables need to be the same between all handled files
                raise ValueError("If multiple files are specified, all files must be timesteps (e.g. xgc.*.XXXXX.bp).  Put other files in other requests")
            if is_timestep and f_ftype(file, is_timestep) != file_type:
                raise ValueError("All timestep files must be of same type (3d, f3d, 2d, fsourcediag, etc)")

        # ---- Step 2: Request variable data in all files from server ----
        data = receive_all_files_all_vars(server_host, files, variables, starts, counts, checksum_method, cast_to, timeout)

    except Exception as e:  # No matter what, we need to return something
        log.exception(f"{type(e).__name__}({e})")
        traceback.print_exc()
        data = {"status":"error", "message":f"dataman_client : request_files_data : Failure to get data, exception: {type(e).__name__},({e})"}
    finally:
        try: log.end_log(log_thread_handle)
        except: pass

    return data

def request_stream_metadata(server_host: str, stream_var: str, timeout: float = DEFAULT_TIMEOUT, set_val: bool = False):
    data = ""
    try:
        log_thread_handle = log.begin_log()
        log.debug("server_host: %s, stream_var: %s, timeout: %s", server_host, stream_var, timeout)

        assert(VERSION == SERVER_VERSION)  # Check that we have same version of server and client scripts on disk locally
        if not stream_var == "server_version":  # Avoid an infinite recursion bug
            assert(VERSION == request_server_version(server_host))  # Check that running server reports same version

        # STREAM_METADATA = ["base_folder","dataman_port","dataman_bufsize","dataman_timeout","server_version","shutdown_server","is_debug","is_perf","last_succ"]
        if stream_var not in STREAM_METADATA:
            raise ValueError(f"ERROR:  dataman_client : request_files_data : requested stream metadata variable is not a valid option: {stream_var}, options: {STREAM_METADATA}")

        stream = STREAM_UUID
        request = {}
        request["stream"] = stream
        request["files"] = ["dummy.bp"]
        request["variables"] = [stream_var]
        if set_val and stream_var == "is_debug":
            request["debug"] = DEBUG
        if set_val and stream_var == "is_perf":
            request["perf"] = PERF
        elif set_val and stream_var == "dataman_bufsize":
            request["bufsize"] = DATAMAN_BUFSIZE

        s = open_socket_and_connect(server_host)
        send_control_signal(sock_lock, s, request)
        ret = receive_control_signal(sock_lock, s)

        data = ret.get("message")    # message may be a variety of types, corresponding to the metadata var data type

        if stream_var == "server_version":   # Since we had to skip the check above for "server_version" request
            assert(VERSION == data)
        if set_val and stream_var == "is_debug":
            assert(DEBUG == data)
        elif set_val and stream_var == "dataman_bufsize":
            assert(DATAMAN_BUFSIZE == data)
    except Exception as e:
        log.exception(f"{type(e).__name__}({e})")
        traceback.print_exc()
    finally:
        try: log.end_log(log_thread_handle)
        except: pass
        try: s.close()
        except: pass

    return data

def request_files_metadata(server_host: str, files: list, timeout: float = DEFAULT_TIMEOUT) -> dict:
    data = {}

    try:
        log_thread_handle = log.begin_log()
        log.debug("server_host: %s, files: %s, timeout: %s", server_host, files, timeout)

        assert(VERSION == SERVER_VERSION)  # Check that we have same version of server and client scripts on disk locally
        assert(VERSION == request_server_version(server_host))  # Check that running server reports same version

        stream = STREAM_UUID
        for file in files:
            request = {}
            request["stream"] = stream
            request["files"] = [file]
            request["variables"] = ["file_metadata"]

            s = open_socket_and_connect(server_host, timeout)    # need to open socket for each file requested
            send_control_signal(sock_lock, s, request)
            ret = receive_control_signal(sock_lock, s)

            data[file] = ret.get("message")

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

def sync_dataman_bufsize(server_host: str, timeout: float = DEFAULT_TIMEOUT) -> None:
    bs = request_dataman_bufsize(server_host, timeout)
    global DATAMAN_BUFSIZE  # sync client to server's value, not other way around
    if bs != DATAMAN_BUFSIZE:
        DATAMAN_BUFSIZE = bs

def request_base_folder(server_host: str, timeout: float = DEFAULT_TIMEOUT) -> str:
    return request_stream_metadata(server_host, "base_folder", timeout)

def request_dataman_port(server_host: str, timeout: float = DEFAULT_TIMEOUT) -> str:
    return request_stream_metadata(server_host, "dataman_port", timeout)

def request_dataman_bufsize(server_host: str, timeout: float = DEFAULT_TIMEOUT) -> int:
    return request_stream_metadata(server_host, "dataman_bufsize", timeout)

def request_dataman_timeout(server_host: str, timeout: float = DEFAULT_TIMEOUT) -> str:
    return request_stream_metadata(server_host, "dataman_timeout", timeout)

def request_server_version(server_host: str, timeout: float = DEFAULT_TIMEOUT) -> str:
    return request_stream_metadata(server_host, "server_version", timeout)

def request_is_debug(server_host: str, timeout: float = DEFAULT_TIMEOUT) -> bool:
    return request_stream_metadata(server_host, "is_debug", timeout)

def request_time_since_last_succ(server_host: str, timeout: float = DEFAULT_TIMEOUT) -> int:
    return time.time() - request_stream_metadata(server_host, "last_succ", timeout)

def shutdown_server(server_host: str, timeout: float = DEFAULT_TIMEOUT) -> str:
    return request_stream_metadata(server_host, "shutdown_server", timeout)

def set_debug_messages(server_host: str, debug: bool = True, timeout: float = DEFAULT_TIMEOUT) -> bool:
    global DEBUG
    DEBUG = debug
    log.set_debug(DEBUG)
    ack = request_stream_metadata(server_host, "is_debug", timeout, True)  # ack contains value of DEBUG global on server
    return ack

def set_perf_messages(server_host: str, perf: bool = True, timeout: float = DEFAULT_TIMEOUT) -> bool:
    set_client_perf_messages(perf)
    return request_stream_metadata(server_host, "is_perf", timeout, True)

def set_client_perf_messages(perf: bool = True) -> bool:
    global PERF
    PERF = perf
    log.set_perf(PERF)

def set_dataman_bufsize(server_host: str, bufsize: int, timeout: float = DEFAULT_TIMEOUT) -> str:
    global DATAMAN_BUFSIZE
    DATAMAN_BUFSIZE = bufsize
    return request_stream_metadata(server_host, "dataman_bufsize", timeout, True)

def get_filename_from_int_list(prefix: str, int_list: list, postfix: str) -> list:
    return [(prefix + f"{n:05d}" + postfix) for n in int_list]

def get_array_slice(arr: np.ndarray, start: int, stop: int, axis=2):
    if start is None:
        start = 0
    if stop is None:
        stop = arr.shape[axis]

    s = [slice(None)] * arr.ndim
    s[axis] = slice(start, stop)

    return arr[tuple(s)]


# For debugging, remove later
if __name__ == "__main__":
    try:
        local = False
        if local:
            svr = '127.0.0.1'
            files = get_filename_from_int_list("E:\\circ_es_tf_normp_turb\\xgc.f3d.", list(range(2, 2002, 2)), ".bp")
            #files = "E:\\circ_es_tf_normp_turb\\xgc.mesh.bp"
        else:
            svr = '10.4.57.16'
            #files = get_filename_from_int_list("/datasets/circ_es_tf_rmp_turb_original_run/xgc.f3d.", list(range(2, 1002, 2)), ".bp")
            files = get_filename_from_int_list("/datasets/_one_offs/rmp_resolution_study/smaller_island_circ_es_tf_rmp_turb/xgc.f3d.", list(range(2, 2162, 2)), ".bp")
            #files = "/datasets/circ_es_tf_normp_turb_original_run/xgc.mesh.bp"

        set_debug_messages(svr)
        set_dataman_bufsize(svr, 512_000_000)
        #tmp = request_files_data(svr, files,['e_den', 'i_den'], [0, 0], [32, 73908], DEFAULT_TIMEOUT, cast_to='float')
        tmp = request_files_data(svr, files, ['e_den', 'i_den'], [0,0], [1,73908], DEFAULT_TIMEOUT, cast_to='float')
        #tmp = request_files_data(svr, files, '', None, None)
        print(tmp)
    except KeyboardInterrupt:
        print("Shutting down")