import sys
import serial

PORT = sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyUSB1"

with serial.Serial(PORT, 115200, timeout=0.5) as s:
    print(f"Connected to {PORT}. Enter a digit 0-9 (q to quit).")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if line.lower() == "q":
            break
        if len(line) != 1 or not line.isdigit():
            print("Enter a single digit 0-9.")
            continue
        s.write(line.encode())
        reply = s.readline().decode(errors="replace").strip()
        if reply:
            print(f"board: {reply}")
