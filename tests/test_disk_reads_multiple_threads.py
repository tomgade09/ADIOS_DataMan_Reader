import threading
import time
import adios2
import numpy as np

# ----------------------------
# Global configuration
# ----------------------------

INT_LIST = range(2,20,2)
BP_FILES = [(f"/datasets/circ_es_tf_rmp_turb_original_run/xgc.f3d.{n:05d}.bp") for n in INT_LIST]

VARIABLE_NAME = "e_den"
N_WORKERS = 1

AD = adios2.Adios()


# ----------------------------
# Worker function
# ----------------------------

def reader_worker(io, bp_file, results, idx):
    """
    Each worker:
      - opens exactly one BP file using adios2.Stream
      - reads one variable fully
      - measures elapsed time and throughput
    """
    t0 = time.perf_counter()

    with adios2.Stream(bp_file, "r") as stream:
        # BP timestep files typically have 1 step
        for step in stream:
            var = step.inquire_variable(VARIABLE_NAME)
            if var is None:
                raise RuntimeError(f"Variable '{VARIABLE_NAME}' not found in {bp_file}")

            shape = var.shape()
            dtype = var.type()
            #data = np.empty(shape, dtype=dtype)

            data = step.read(var)

    t1 = time.perf_counter()

    elapsed = t1 - t0
    nbytes = data.nbytes

    mbps = nbytes / elapsed / 1e6
    gbps = mbps / 1000.0

    results[idx] = {
        "file": bp_file,
        "shape": data.shape,
        "dtype": data.dtype,
        "bytes": nbytes,
        "time": elapsed,
        "mbps": mbps,
        "gbps": gbps,
    }


# ----------------------------
# Main test
# ----------------------------

def main():
    t0 = time.perf_counter()
    n_t = min(N_WORKERS, len(BP_FILES))
    threads = []
    results = [None] * len(BP_FILES)

    ios = []
    for i_t in range(n_t):
        ios.append(AD.declare_io(str(i_t)))

    thd_blocks = len(BP_FILES) // n_t
    if len(BP_FILES) % n_t:
        thd_blocks += 1

    for i_b in range(thd_blocks):
        for i_t in range(n_t):
            i = i_b * n_t + i_t
            if i < len(BP_FILES):
                t = threading.Thread(
                    target=reader_worker,
                    args=(ios[i_t], BP_FILES[i], results, i),
                )
                t.start()
                threads.append(t)

        for t in threads:
            t.join()
        threads = []

    t1 = time.perf_counter()

    # Report results
    for r in results:
        rate = f"{r['gbps']:.2f} Gbps" if r["gbps"] >= 1 else f"{r['mbps']:.2f} Mbps"
        print(
            f"{r['file']}: "
            f"{r['bytes'] / 1e6:.2f} MB read in {r['time']:.4f} s "
            f"→ {rate}"
        )

    print(f"\n\nOVERALL FOR {n_t} THREADS: {t1-t0}s, {8*8*73908*32*len(BP_FILES)/(t1-t0)/1e9} Gbps")


if __name__ == "__main__":
    main()
