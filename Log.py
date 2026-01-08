"""
Log.py : handles logging for server and client, prints to stdout (may add file capability later)

Author: Tom Gade, University of Minnesota
Date: 04 Dec 2025
"""

import copy
import logging
import sys
import time
import inspect
from contextvars import ContextVar

import numpy as np

# =========================
# CONTEXT-LOCAL REQUEST START TIME
# =========================
_request_t0 = ContextVar("request_t0", default=None)

# ==========================
# CUSTOM LOGGER
# ==========================
# Add a "perf" class for performance logging
PERF = 15
logging.PERF = PERF
logging.addLevelName(PERF, "PERF")
def perf(self, msg, *args, **kwargs):
    if self.isEnabledFor(PERF):
        self._log(PERF, msg, args, **kwargs)

logging.Logger.perf = perf

class ADIOSDataManLog:
    def __init__(self, t0: float, name: str, debug: bool = False, perf: bool = True):
        self.t0 = t0
        self._debug = debug
        self._perf = perf

        self.logger = logging.getLogger(name)
        self.logger.propagate = False
        self.logger.handlers.clear()     # Expectation is that this logger fully owns its handlers

        self.logger.setLevel(logging.DEBUG if self._debug else logging.PERF if self._perf else logging.INFO)

        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(self._formatter())
        self.logger.addHandler(handler)

        self._printed_header = False

    def print_header_maybe(self):
        if self._printed_header:
            return

        legend = ("LVL: (D) Debug, (P) Perf, (M) Info / Msg, (W) Warning, (E) Error, (F) Fatal / Exception / Critical")

        header = (
            f"{'ELAPSED (S)':<12}  "
            f"{'LVL':<4} "
            f"{'CALLER (DEBUG ONLY)':<32} "
            f"{'FUNCTION':<32} "
            f"{'MESSAGE'}"
        )

        underline = (
            f"{'-' * 12}  "
            f"{'-' * 4} "
            f"{'-' * 32} "
            f"{'-' * 32} "
            f"{'-' * 64}"
        )

        # Emit directly to handlers to avoid recursion / formatting surprises
        for h in self.logger.handlers:
            h.stream.write("\n\n" + legend + "\n")
            h.stream.write(header + "\n")
            h.stream.write(underline + "\n")
            h.flush()

        self._printed_header = True

    def find_nth_caller_name_and_lineno(self, n):
        ret = "not_found():00"
        try:
            stack = inspect.stack()
            idx = -1
            count = 0
            while idx < len(stack)-1 and count < n:
                idx += 1
                if "dataman_client.py" in stack[idx].filename or "dataman_server.py" in stack[idx].filename:
                    count += 1
            # looking for the second element in the stack from the server/client py files - caller of caller
            # generally, finds something - if count != 2 (we reach the end of stack), the last element of stack is used

        except Exception as e:
            if n >= 2:
                self._debug = False  # prevents infinite recursion - this only runs when _debug = True and the below line will run this again unless we switch off
                self.warning(f"Failed to find caller of caller, {type(e).__name__}({e})")
                self._debug = True   # set back to original value
            else:
                pass # don't try if we're finding caller - doesn't exclusively run when _debug = True as above - again prevents inf recursion

        try: ret = f"{stack[idx].function}():{stack[idx].lineno}"
        except: pass

        return ret


    def _formatter(self):
        class _Formatter(logging.Formatter):
            def format(inner_self, record):
                elapsed = record.created - (_request_t0.get() or self.t0)
                record.elapsed = f"[{elapsed:010.4f}]"

                # Short level tag
                record.levelshort = {
                    logging.DEBUG: "(D)",
                    logging.PERF: "(P)",
                    logging.INFO: "(M)",
                    logging.WARNING: "(W)",
                    logging.ERROR: "(E)",
                    logging.CRITICAL: "(F)",
                }.get(record.levelno, "(?)")

                # Caller-of-caller info (DEBUG only)
                if self._debug and record.levelno == logging.DEBUG:
                    try:
                        record.caller = self.find_nth_caller_name_and_lineno(2)
                    except Exception:
                        record.caller = "not_found():00"
                else:
                    record.caller = ""

                record.funcNameLoc = f"{record.funcName}():{record.lineno}"

                return super().format(record)

        fmt = (
            "%(elapsed)s  "
            "%(levelshort)-4s "
            "%(caller)-32s "
            "%(funcNameLoc)-32s "
            "%(message)s"
        )

        return _Formatter(fmt)

    # ==========================
    # PUBLIC API
    # ==========================
    def set_debug(self, enabled: bool = True):
        self._debug = bool(enabled)
        self.logger.setLevel(logging.DEBUG if self._debug else logging.PERF)

    def set_perf(self, enabled:bool = True):
        self._perf = bool(enabled)
        if not self._debug:   # Perf is a logging level between debug and info - if debug is set, perf is always printed
            self.logger.setLevel(logging.PERF if self._perf else logging.INFO)

    def begin_log(self):
        """Call at the start of handling a request to start elapsed time from now."""
        return _request_t0.set(time.time())

    def end_log(self, token):
        """Call when request handling finishes to reset context."""
        _request_t0.reset(token)

    def truncate_arg(self, arg):
        arg_c = copy.deepcopy(arg)
        if (isinstance(arg, list) or isinstance(arg, tuple)) and len(arg) > 2 and len(str(arg)) > 61:
            arg_c = str(arg[0:2]) + f" ... (plus {len(arg)-2} more elems)"
        elif isinstance(arg, dict):
            for key in arg_c:
                arg_c[key] = self.truncate_arg(arg_c[key])
        return arg_c

    def debug(self, msg, *args):
        if not self._debug:
            return
        args_c = tuple(self.truncate_arg(arg) for arg in args)

        self.print_header_maybe()
        self.logger.debug(msg, *args_c, stacklevel=2)

    def info(self, msg, *args):
        self.print_header_maybe()
        self.logger.info(msg, *args, stacklevel=2)

    def warning(self, msg, *args):
        self.print_header_maybe()
        self.logger.warning(msg, *args, stacklevel=2)

    def error(self, msg, *args):
        self.print_header_maybe()
        self.logger.error(msg, *args, stacklevel=2)

    def exception(self, msg, *args):
        self.print_header_maybe()
        self.logger.exception(msg, *args, stacklevel=2)

    def perf(self, pc_time, nbytes, msg, *args):   # make sure to pass string and args as ("<message> %.<n>f", <number>) instead of (f"<message> {<num>:.<n>f}) for performance
        if not self._perf:
            return
        #self.print_header_maybe()    # Don't want to print header in performance section.  Leaving commented out for awareness
        if pc_time and nbytes:  # at least force caller to specify as 0 if a time isn't part of the call
            _bps = 8 * nbytes / pc_time / 1e6
            if _bps > 1000:
                self.logger.perf("Elapsed time: %2.4f s, Gbps: %3.3f - " + msg, pc_time, _bps/1000, *args)
            else:
                self.logger.perf("Elapsed time: %2.4f s, Mbps: %3.3f - " + msg, pc_time, _bps, *args)
        elif pc_time:
            self.logger.perf("Elapsed time: %2.4f s - " + msg, pc_time, *args)
        else:
            self.logger.perf(msg, *args)
