import adios2
import threading
import time
import numpy as np

DATAMAN_PORT = 50010  # pick an unused port
STREAM_NAME = "test_stream"

def writer_thread():
    try:
        ad = adios2.Adios()
        io = ad.declare_io("writer_io")
        io.set_engine("DataMan")
        io.set_parameters({
            "IPAddress": "127.0.0.1",
            "Port": str(DATAMAN_PORT),
            "Timeout": "5"
        })
        print("[Writer] Opening stream...")
        writer = io.open(STREAM_NAME, adios2.Mode.Write)
        print("[Writer] Stream opened successfully")
        # Send one step of dummy data
        data = np.arange(10)
        writer.BeginStep()
        var = writer.DefineVariable("payload", data, [])
        writer.Put(var, data)
        writer.EndStep()
        time.sleep(1)  # keep stream alive for reader
        writer.Close()
        print("[Writer] Finished")
    except Exception as e:
        print("[Writer] Exception:", e)

def reader_thread():
    try:
        time.sleep(0.5)  # allow writer to bind first
        ad = adios2.Adios()
        io = ad.declare_io("reader_io")
        io.set_engine("DataMan")
        io.set_parameters({
            "IPAddress": "127.0.0.1",
            "Port": str(DATAMAN_PORT),
            "Timeout": "5"
        })
        print("[Reader] Opening stream...")
        reader = io.open(STREAM_NAME, adios2.Mode.Read)
        print("[Reader] Stream opened successfully")
        step = reader.BeginStep(timeoutSeconds=2.0)
        if step == adios2.StepStatus.OK:
            var = io.inquire_variable("payload")
            data = reader.Get(var)
            reader.EndStep()
            print("[Reader] Data received:", data)
        reader.Close()
        print("[Reader] Finished")
    except Exception as e:
        print("[Reader] Exception:", e)

# Run threads
t_writer = threading.Thread(target=writer_thread)
t_reader = threading.Thread(target=reader_thread)

t_writer.start()
t_reader.start()

t_writer.join()
t_reader.join()

print("Both threads finished")
