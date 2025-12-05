# /mnt/datasets/               # your BP files
# /dataman/                    # folder to contain Docker-related files
# /dataman/dataman_server.py   # the server script you just pasted
# /dataman/dataman_client.py   # the client script (next)

# Build: docker build -t dataman_server:latest .

# Run: docker run -d \
       #  --name dataman_server \
       #  -p 50000:50000 \
       #  -p 50001:50001 \
       #  -v /mnt/datasets:/datasets:ro \
       #  -e DATAMAN_CONTROL_PORT=50001 \
       #  -e DATAMAN_PORT=50000 \
       #  -e CHECKSUM_METHOD=md5 \
       #  dataman_server:latest

# Base image
FROM python:3.11-slim

# Install required system packages
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    libzmq3-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
RUN pip install --no-cache-dir \
    numpy \
    adios2

# Set environment variables (can be overridden at runtime)
ENV DATAMAN_CONTROL_PORT=50001
ENV DATAMAN_PORT=50000
ENV DATAMAN_MAX_WORKERS=5
ENV CHECKSUM_METHOD=none

# Create working directory
WORKDIR /app

# Copy server and client scripts into the container
COPY dataman_server.py /app/dataman_server.py
COPY dataman_client.py /app/dataman_client.py

# Expose ports
EXPOSE 50000 50001

# Set default command to run server
CMD ["python", "dataman_server.py"]
