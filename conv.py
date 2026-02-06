import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# signals
f = np.array([1,2,3,2,1])
g = np.array([1,1,1])

nf = np.arange(len(f))        # f at n = 0..4
ng = np.arange(len(g))        # g at n = 0..2
g_flip = g[::-1]

x = np.convolve(f, g)         # length 7

# ---- OUTPUT AXIS (theory labeling): -2 .. 4 ----
nx_out = np.arange(-(len(g)-1), -(len(g)-1) + len(x))   # -2..4

# ---- SLIDING AXIS (keep sliding): -2 .. 6 ----
n_anim = np.arange(-(len(g)-1), len(x))                 # -2..6  (9 frames)

fig, axs = plt.subplots(2,2, figsize=(12,8))
ax_f, ax_g, ax_x, ax_anim = axs[0,0], axs[0,1], axs[1,0], axs[1,1]

stem_kw_f = dict(linefmt='b-', markerfmt='bo', basefmt=" ")
stem_kw_g = dict(linefmt='r-', markerfmt='ro', basefmt=" ")
stem_kw_x = dict(linefmt='k-', markerfmt='ko', basefmt=" ")

# static plots
ax_f.stem(nf, f, **stem_kw_f); ax_f.set_title("f(n)")
ax_g.stem(ng, g, **stem_kw_g); ax_g.set_title("g(n)")
ax_x.stem(nx_out, x, **stem_kw_x); ax_x.set_title("x(n)=f*g  (n=-2..4)")

for a in [ax_f, ax_g, ax_x, ax_anim]:
    a.set_xlim(-3, 8)                 # wide enough for sliding to 6
    a.set_ylim(0, max(x)+1)
    a.grid(False)
    a.set_xlabel("n"); a.set_ylabel("amp")

def update(i):
    ax_anim.clear()

    n = n_anim[i]              # sliding time index: -2..6
    ng_shift = n - ng          # shift flipped kernel

    # plot f and sliding kernel
    ax_anim.stem(nf, f, **stem_kw_f)
    ax_anim.stem(ng_shift, g_flip, **stem_kw_g)

    # plot output progressively for n=-2..4, then hold full output for n=5,6
    if n <= nx_out[-1]:  # n <= 4
        j = n - nx_out[0]        # maps n=-2..4 to j=0..6
        ax_anim.stem(nx_out[:j+1], x[:j+1], **stem_kw_x)
    else:
        ax_anim.stem(nx_out, x, **stem_kw_x)  # hold full output after n=4

    ax_anim.set_title(f"sliding step n = {n}  (output shown on -2..4)")
    ax_anim.set_xlim(-3, 8)
    ax_anim.set_ylim(0, max(x)+1)
    ax_anim.grid(False)
    ax_anim.set_xlabel("n"); ax_anim.set_ylabel("amp")

    return []

ani = FuncAnimation(fig, update, frames=len(n_anim), interval=700, blit=False)
ani.save("convolution.mp4", fps=2)
plt.show()
