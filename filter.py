import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ---------------- noisy signal ----------------
np.random.seed(0)

N = 120
n = np.arange(N)

x_clean = 2 + np.sin(2*np.pi*n/30)
noise = 1.5 * np.random.randn(N)
x = x_clean + noise

# ---------------- blur kernel ----------------
L = 30
h = np.ones(L) / L
nh = np.arange(L)

# ---------------- convolution ----------------
y = np.convolve(x, h)
ny = np.arange(len(y))

# center-align output
m = (L - 1) // 2
y2 = y[m : m + N]
n2 = np.arange(len(y2))

# ---------------- figure ----------------
fig, axs = plt.subplots(2, 2, figsize=(12, 8))

ax_x, ax_h = axs[0,0], axs[0,1]
ax_y, ax_anim = axs[1,0], axs[1,1]

# common limits
xlim = (-2, N + L + 5)
ylim = (min(x)-1, max(x)+1)

# consistent styles
stem_x = dict(linefmt='b-', markerfmt='bo', basefmt=" ")
stem_h = dict(linefmt='r-', markerfmt='ro', basefmt=" ")
stem_y = dict(linefmt='k-', markerfmt='ko', basefmt=" ")

# ---------------- static plots ----------------
ax_x.stem(n, x, **stem_x)
ax_x.set_title("Noisy signal x(n)")
ax_x.set_xlim(*xlim); ax_x.set_ylim(*ylim)
ax_x.set_xlabel("n"); ax_x.set_ylabel("amp"); ax_x.grid(False)

ax_h.stem(nh, h, **stem_h)
ax_h.set_title(f"Blur kernel h(n), L={L}")
ax_h.set_xlim(*xlim); ax_h.set_ylim(0, max(x)+1)
ax_h.set_xlabel("n"); ax_h.set_ylabel("amp"); ax_h.grid(False)

ax_y.stem(n2, y2, **stem_y)
ax_y.set_title("Blurred output y(n)=x*h")
ax_y.set_xlim(*xlim); ax_y.set_ylim(*ylim)
ax_y.set_xlabel("n"); ax_y.set_ylabel("amp"); ax_y.grid(False)

# ---------------- animation function ----------------
def update(i):
    ax_anim.clear()

    # original noisy signal
    ax_anim.stem(n, x, **stem_x)

    # shifted kernel (visual sliding window)
    nh_shift = i - nh
    ax_anim.stem(nh_shift, h[::-1], **stem_h)

    # partial convolution output
    ax_anim.stem(ny[:i+1], y[:i+1], **stem_y)

    ax_anim.set_title(f"Blurring via convolution (step n={i})")
    ax_anim.set_xlim(*xlim); ax_anim.set_ylim(*ylim)
    ax_anim.set_xlabel("n"); ax_anim.set_ylabel("amp")
    ax_anim.grid(False)

    return []

# ---------------- create animation ----------------
ani = FuncAnimation(
    fig,
    update,
    frames=len(y),
    interval=80,   # ms per frame
    blit=False
)

# ---------------- save to MP4 ----------------
ani.save("blurring_1d_conv2.mp4", fps=12)

plt.show()
