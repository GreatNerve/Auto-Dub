"""Spike: capture one window while it is covered, and measure frame rate and delay."""
import subprocess
import sys
import time

if sys.argv[1:] == ["show"]:
    import tkinter as tk

    root = tk.Tk()
    root.title(sys.argv[0] and "AutoDub capture test")
    root.geometry("900x500+200+150")
    label = tk.Label(root, bg="black", fg="white", font=("Arial", 30, "bold"))
    label.pack(fill="both", expand=True)

    def tick(i=[0]):
        i[0] ^= 1
        label.config(bg="white" if i[0] else "black", text="Line of dialogue")
        root.update_idletasks()
        print(i[0], time.time(), flush=True)
        root.after(300, tick)

    def cover():
        top = tk.Toplevel(root)
        top.geometry("960x560+170+120")
        top.configure(bg="red")
        top.lift()

    root.after(100, tick)
    root.after(4000, cover)
    root.after(9000, root.destroy)
    root.mainloop()
    sys.exit()

import numpy as np  # noqa: E402
from windows_capture import WindowsCapture  # noqa: E402

child = subprocess.Popen([sys.executable, __file__, "show"], stdout=subprocess.PIPE, text=True)
time.sleep(1.5)
cap = WindowsCapture(cursor_capture=False, draw_border=False, window_name="AutoDub capture test")
seen, count, size = [], [0], [None]


@cap.event
def on_frame_arrived(frame, control):
    now = time.time()
    count[0] += 1
    size[0] = frame.frame_buffer.shape
    v = int(frame.frame_buffer[60, 40, :3].mean() > 127)
    if not seen or seen[-1][0] != v:
        seen.append((v, now))


@cap.event
def on_closed():
    pass


start = time.time()
control = cap.start_free_threaded()
time.sleep(6.5)
control.stop()
child.wait(timeout=10)
shown = [(int(a), float(b)) for a, b in (x.split() for x in child.stdout.read().splitlines())]
delays, covered = [], 0
for v, t in seen[1:]:
    prior = [b for a, b in shown if a == v and b <= t]
    if prior:
        delays.append((t - prior[-1]) * 1000)
        covered += t > shown[0][1] + 4.2
print(f"frame {size[0]}, {count[0]} frames, {len(seen)} changes seen ({covered} while covered), delay median {np.median(delays):.0f} ms, worst {max(delays):.0f} ms")
