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
import numpy as np
from numbers import Number
from typing import Union

from Log import ADIOSDataManLog
from dataman_server import receive_control_signal, send_control_signal, compute_checksum, VERSION as SERVER_VERSION, \
    STREAM_METADATA, map_adios_type_to_numpy
from tests.test_dataman_reader import reader_thread

CONTROL_PORT = int(os.environ.get("DATAMAN_CONTROL_PORT", 50001))
DATAMAN_PORT = int(os.environ.get("DATAMAN_PORT", 50002))
DATAMAN_TIMEOUT = "30.0"
DEFAULT_TIMEOUT = 20.0
DEFAULT_CKSUM = "none"
STREAM_UUID = "client-" + uuid.uuid4().hex[:12]
RECV_BUF = 16 * 1024
DATAMAN_BUFSIZE = 128000000
DEBUG = False
PERF = True

VERSION = "2.2"    # Need a way to check versions - since server functions are imported

log = ADIOSDataManLog(time.time(), "ADIOS2 DataMan Client", DEBUG, PERF)


#
# ---------------- Thread-Executed Functions ----------------
#
def send_steps_complete_thread(s: socket.socket, reader_status: dict, t_update: float = 5.0):
    num_done = -1
    while not reader_status["done"]:
        num_done = reader_status["step_done"]
        time.sleep(t_update)
        log.debug("Sending steps done %s", num_done)
        send_control_signal(s, {"status":"ok", "step_done": num_done, "done": False}, True)

    send_control_signal(s, {"status":"ok", "step_done": reader_status["done"], "done": True}, True)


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
            log.error("Did not inquire_variable(%s) successfully within timeout %s s, # retries %s", varname, timeout, retry_count)
            break   # let caller determine if failure to inquire_variable is a fatal error or not
        log.debug("Had to retry inquire_variable(%s) %s times, time elapsed %s s, sleep %s s, timeout %s s", varname, retry_count, time.time()-t0, slp, timeout)

    return var

def read_from_stream(s: socket.socket, io: adios2.IO, server_host: str, nfiles: int, varnames: list = None, timeout: float = DEFAULT_TIMEOUT) -> dict:
    log.debug("IO %s, server_host %s, varnames %s, timeout %s", io._name, server_host, varnames, timeout)

    io.set_engine("DataMan")
    io.set_parameters({"IPAddress": server_host,
                       "Port": str(DATAMAN_PORT),
                       "Timeout": DATAMAN_TIMEOUT,
                       "MaxStepBufferSize": str(DATAMAN_BUFSIZE),
                       "Threading": "false"})

    data = {}
    vars = []
    vars_shp = []
    step_idx = -1

    reader_status = {"step_done": step_idx, "done": False}
    reader_status_send_thread = threading.Thread(target=send_steps_complete_thread, args=(s, reader_status))
    reader_status_send_thread.start()

    t_dm_sync = time.perf_counter()
    with adios2.Stream(io, io._name, "r") as stream:
        log.debug("Elapsed time: %2.4f s - Time spent waiting for writer", time.perf_counter()-t_dm_sync)
        for _ in stream.steps():
            t_tot = 0
            nbytes = 0
            step_idx += 1

            varmeta = inquire_var_with_timeout(io, "meta", timeout)
            meta = json.loads(stream.read(varmeta))
            data[f"meta_step_{step_idx}"] = meta
            chunk_frst = meta["chunk_frst"]
            chunk_last = meta["chunk_last"]
            chunk_size = meta["chunk_size"]    # Included since the last chunk will likely not be full of relevant data - only read the mem that has valid data

            if len(vars) == 0:                 # Only inquire_variable once - this implies a contract with server that variable doesn't change size
                for varname in varnames:
                    vars.append(inquire_var_with_timeout(io, varname, timeout))
                    vars_shp.append(vars[-1].shape())
                    if varname not in data:  # TODO: need to handle other non-num types - string is the only one I can think of now - maybe it's not an issue
                        np_type = map_adios_type_to_numpy(vars[-1].type())
                        data[varname] = np.empty(vars_shp[-1][0:2] + [nfiles, ], dtype=np_type) + 1.0

            for iv,(varname,vardata) in enumerate(zip(varnames,vars)):
                if vardata is None:
                    raise RuntimeError(f"Failed to inquire variable {varname} from stream")

                shape = vardata.shape()
                if shape != vars_shp[iv]:  # See above comment about implied contract with server
                    raise RuntimeError(f"Shape of variable has changed from initial inquire_variable().  Shape must be constant across steps")
                log.debug("Reading variable: %s from stream, shape: %s, type: %s, step: %s", varname, shape, vardata.type(), step_idx)
                #stream.read_in_buffer(vardata,data[varname][:,:,chunk_frst:chunk_last])

                t0 = time.perf_counter()
                data[varname][:,:,chunk_frst:chunk_last] = stream.read(vardata, count=shape[0:2] + [chunk_size,], start=[0,0,0])  # Assumption that data sent is 3D
                t1 = time.perf_counter()

                t_tot += t1-t0
                nbytes += data[varname][:,:,chunk_frst:chunk_last].nbytes

            log.perf(t_tot, nbytes, "Read one 'step' of vars from DataMan stream, step: %d", step_idx)
            reader_status["step_done"] = step_idx

    reader_status["done"] = True
    reader_status_send_thread.join()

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

        send_control_signal(conn, request, False)  # Waits for ACK, checks for success

        # ---- Receive Variables over Dataman ----
        filedata = read_from_stream(conn, io, server_host, len(files), variables)

        # We have to invert the normal order here - receive overall "ok" from server (verifies server is tracking transmission completed successfully)
        # Then we have to tell the server it's ok to move to next req / close conn - that's the meaning of "ok" here - not that the data is verified good
        ack = receive_control_signal(conn, timeout, False)  # server's final word: did transmission complete?  don't raise, we need to tell server "ok"
        # send_control_signal(conn, {"status":"ok","message":"request complete"}, True)
        if ack.get("status") != "ok":
            raise RuntimeError(f"Overall request error.  Server did not send 'status':'ok' at end of transmission: {ack.get('message')}")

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

        # Need to make sure buffer sizes match up - request bufsize from server and update the global here
        bufsz = request_dataman_bufsize(server_host)
        global DATAMAN_BUFSIZE
        if bufsz != DATAMAN_BUFSIZE:
            log.debug("DataMan buffer size mismatch.  server: %s, client: %s.  Updating client bufsize", bufsz, DATAMAN_BUFSIZE)
            DATAMAN_BUFSIZE = bufsz

        log.debug("server_host: %s, file[0]: %s, # files: %s, variables: %s, starts: %s, counts: %s", server_host, files[0], len(files), variables, starts, counts)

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

        if stream_var not in STREAM_METADATA:
            raise ValueError(f"ERROR:  dataman_client : request_files_data : requested stream metadata variable is not a valid option: {stream_var}, options: {STREAM_METADATA}")

        stream = STREAM_UUID
        request = {}
        request["stream"] = stream
        request["files"] = ["dummy.bp"]
        request["variables"] = [stream_var]    # STREAM_METADATA = ["base_folder","dataman_port","dataman_bufsize","dataman_timeout","server_version","shutdown_server","is_debug"]
        if set_val and stream_var == "is_debug":
            request["debug"] = DEBUG
        elif set_val and stream_var == "dataman_bufsize":
            request["bufsize"] = DATAMAN_BUFSIZE

        s = open_socket_and_connect(server_host)
        ret = send_control_signal(s, request, False)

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
            ret = send_control_signal(s, request, False)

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

def shutdown_server(server_host: str, timeout: float = DEFAULT_TIMEOUT) -> str:
    return request_stream_metadata(server_host, "shutdown_server", timeout)

def set_debug_messages(server_host: str, debug: bool = True, timeout: float = DEFAULT_TIMEOUT) -> bool:
    global DEBUG
    DEBUG = debug
    log.set_debug(DEBUG)
    ack = request_stream_metadata(server_host, "is_debug", timeout, True)  # ack contains value of DEBUG global on server
    return ack

def set_client_perf_messages(server_host: str, perf: bool = True, timeout: float = DEFAULT_TIMEOUT) -> bool:
    global PERF
    PERF = perf
    log.set_perf(PERF)

def set_dataman_bufsize(server_host: str, bufsize: int, timeout: float = DEFAULT_TIMEOUT) -> str:
    global DATAMAN_BUFSIZE
    DATAMAN_BUFSIZE = bufsize
    return request_stream_metadata(server_host, "dataman_bufsize", timeout, True)

def get_filename_from_int_list(prefix: str, int_list: list, postfix: str) -> list:
    return [(prefix + f"{n:05d}" + postfix) for n in int_list]


# For debugging, remove later
if __name__ == "__main__":
    try:
        #svr = '127.0.0.1'
        svr = '10.4.57.16'
        set_debug_messages(svr)
        #print(set_dataman_bufsize(svr, 256000000))
        files = get_filename_from_int_list("/datasets/circ_es_tf_rmp_turb_original_run/xgc.f3d.", list(range(2, 2002, 2)), ".bp")
        #tmp = request_files_data(svr, files,['e_den', 'i_den'], [0, 0], [32, 73908], DEFAULT_TIMEOUT, cast_to='float')
        tmp = request_files_data(svr, files, ['e_den', 'i_den'], None, None, DEFAULT_TIMEOUT, cast_to='float')
        print(tmp)
    except KeyboardInterrupt:
        print("Shutting down")