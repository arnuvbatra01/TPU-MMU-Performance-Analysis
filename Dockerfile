# Checks the project's results on any OS, without the board (see README.MD):
#
#   docker build -t tpu .
#   docker run --rm tpu

FROM python:3.13.18-slim-trixie

# Verilator simulates the RTL, and needs g++ and make to build the simulation.
# Debian 13 has Verilator 5.032; the testbench needs 5 or later.
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ make verilator \
    && rm -rf /var/lib/apt/lists/* \
    && verilator --version | grep -E '^Verilator ([5-9]|[1-9][0-9])\.'

ENV PYTHONUNBUFFERED=1
WORKDIR /tpu

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# The MNIST test set (1.7 MB, checked by SHA-256), so running needs no network.
COPY MNIST/__init__.py MNIST/config.py MNIST/data.py MNIST/
RUN python -m MNIST.data

COPY . .

CMD ["python", "reproduce.py", "--out", "/out"]
