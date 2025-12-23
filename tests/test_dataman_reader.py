import adios2
import threading
import time
import numpy as np

DATAMAN_PORT = 50100  # pick an unused port
STREAM_NAME = "test_stream"

def writer_thread():
    try:
        ad = adios2.Adios()
        io = ad.declare_io("writer_io")
        io.set_engine("DataMan")
        io.set_parameters({
            "IPAddress": "127.0.0.1",
            "Port": str(DATAMAN_PORT),
            "Timeout": "5",
            "RendezvousReaderCount": "1" # set this explicitly - this will block on writer until a reader connects
        })
        print("[Writer] Opening stream...")
        writer = io.open(STREAM_NAME, adios2.Mode.Write)
        print("[Writer] Stream opened successfully")
        # Send one step of dummy data
        data = np.arange(10)
        print("[Writer] Data sent:", data, "Type: ", np.dtype(data[0]))
        writer.begin_step()
        var = io.define_variable("payload", data, shape=[len(data)])
        var.set_selection([[0], [len(data)]])
        writer.put(var, data)
        writer.end_step()
        time.sleep(1)  # keep stream alive for reader
        writer.close()
        print("[Writer] Finished")
    except Exception as e:
        print("[Writer] Exception:", e)

def reader_thread():
    try:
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
        step = reader.begin_step()
        if step == adios2.StepStatus.OK:
            print(np.dtype(np.arange(10)[0]))
            data = np.zeros(10, dtype="int64")
            var = io.inquire_variable("payload")
            print("Variable: ", var, " Count: ", var.count(), " Name: ", var.name(), " Operations: ", var.operations())
            print("Selection Sz: ", var.selection_size(), " Single Val?: ", var.single_value(), " Type: ", var.type())
            reader.get(var, data)
            reader.end_step()
            print("[Reader] Data received:", data)
        reader.close()
        print("[Reader] Finished")
    except Exception as e:
        print("[Reader] Exception:", e)

if __name__ == "__main__":
    time.sleep(2)    
    reader_thread()
#if __name__ == "__main__":
#    # Run threads
#    t_writer = threading.Thread(target=writer_thread, args=(1,2))
#    t_reader = threading.Thread(target=reader_thread, args=(1,2))

#    t_writer.start()
#    print('t_writer returned.  sup')
#    t_reader.start()
#    print('t_reader returned.  sup')

#    time.sleep(5)

#    t_writer.join()
#    t_reader.join()

#    print("Both threads finished")
