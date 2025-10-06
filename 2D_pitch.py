import sys
import math
import serial
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle
from collections import deque

# ----- CONFIG -----
PORT = 'COM3'       # Change to match your serial port
BAUD = 115200
WINDOW = 200        # Number of samples shown

# Open serial connection
ser = serial.Serial(PORT, BAUD, timeout=1)

# Buffers for data
pitch_buf = deque(maxlen=WINDOW)
x_idx = deque(maxlen=WINDOW)

# ----- FIGURE SETUP -----
fig = plt.figure(figsize=(9,5))

# Top plot: time-series for pitch
ax1 = fig.add_subplot(2,1,1)
(line_pitch,) = ax1.plot([], [], label="Pitch (°)", color='tab:blue')
ax1.set_xlim(0, WINDOW)
ax1.set_ylim(-90, 90)
ax1.set_xlabel("Samples")
ax1.set_ylabel("Angle (°)")
ax1.set_title("MPU6050 Pitch (Y)")
ax1.legend(loc="upper right")

# Bottom plot: 2D tilt bar for pitch
ax2 = fig.add_subplot(2,1,2)
ax2.set_xlim(-2, 2)
ax2.set_ylim(-1.2, 1.2)
ax2.set_aspect('equal', adjustable='box')
ax2.set_xticks([])
ax2.set_yticks([])
ax2.set_title("Pitch-driven Tilt")

# Create the tilt bar (centered rectangle)
bar = Rectangle((-1.5, -0.1), 3.0, 0.2, angle=0, color='skyblue', ec='black')
ax2.add_patch(bar)

# ----- FUNCTIONS -----
def update_bar_angle(angle_deg):
    """Rotate the bar around its center according to pitch angle."""
    t = plt.matplotlib.transforms.Affine2D() \
        .rotate_deg_around(0, 0, angle_deg) + ax2.transData
    bar.set_transform(t)

def parse_line(line):
    """Parse serial line 'pitch,roll' and return pitch only."""
    try:
        parts = line.strip().split(',')
        if len(parts) < 1:
            return None
        pitch = float(parts[0])
        return pitch
    except:
        return None

def init():
    line_pitch.set_data([], [])
    update_bar_angle(0)
    return (line_pitch, bar)

def update(frame):
    # Read several lines quickly
    for _ in range(5):
        raw = ser.readline().decode(errors='ignore')
        if not raw:
            break
        pitch = parse_line(raw)
        if pitch is None:
            continue
        pitch_buf.append(pitch)
        x_idx.append(len(x_idx) + 1 if x_idx else 1)

    # Update time-series graph
    xs = list(range(len(x_idx)))
    line_pitch.set_data(xs, list(pitch_buf))
    ax1.set_xlim(max(0, len(xs)-WINDOW), max(WINDOW, len(xs)))

    # Update tilt bar
    if pitch_buf:
        update_bar_angle(pitch_buf[-1])

    return (line_pitch, bar)

# Animate
ani = animation.FuncAnimation(fig, update, init_func=init, interval=30, blit=True)
plt.tight_layout()
plt.show()
