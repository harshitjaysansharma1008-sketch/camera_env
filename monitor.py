import psutil
import time
import csv
from datetime import datetime

INTERVAL = 0.1  # 100 ms

# Find python process running start_server.py
server = None

for p in psutil.process_iter(["pid", "name", "cmdline"]):
    try:
        cmd = " ".join(p.info["cmdline"] or [])
        if "start_server.py" in cmd:
            server = p
            break
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass

if server is None:
    print("ERROR: start_server.py is not running.")
    exit()

print(f"Monitoring server PID: {server.pid}")
print("Perform your test now.")
print("Press CTRL+C when finished.\n")

# Prime CPU measurement
server.cpu_percent(None)

rows = []

try:
    while True:
        cpu = server.cpu_percent(None)
        ram_mb = server.memory_info().rss / (1024 * 1024)

        rows.append([datetime.now().isoformat(), cpu, ram_mb])

        print(
            f"\rCPU: {cpu:6.1f}%   RAM: {ram_mb:8.2f} MB",
            end=""
        )

        time.sleep(INTERVAL)

except KeyboardInterrupt:
    pass

if not rows:
    print("\nNo measurements collected.")
    exit()

cpus = [r[1] for r in rows]
rams = [r[2] for r in rows]

print("\n\n========== RESULTS ==========")
print(f"Samples       : {len(rows)}")
print(f"Duration      : {len(rows) * INTERVAL:.1f} sec")
print(f"Average CPU   : {sum(cpus)/len(cpus):.2f}%")
print(f"Peak CPU      : {max(cpus):.2f}%")
print(f"Average RAM   : {sum(rams)/len(rams):.2f} MB")
print(f"Peak RAM      : {max(rams):.2f} MB")
print(f"Minimum RAM   : {min(rams):.2f} MB")
print("=============================")

with open("performance.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["timestamp", "cpu_percent", "ram_mb"])
    writer.writerows(rows)

print("\nFull measurements saved to performance.csv")