#!/bin/bash

set -e

cd /app
export ADIOS2_ROOT=/opt/adios2
export LD_LIBRARY_PATH=$ADIOS2_ROOT/lib:$LD_LIBRARY_PATH
export PYTHONPATH=$ADIOS2_ROOT/lib/python3.12/site-packages:$PYTHONPATH

python3 -u dataman_server.py
