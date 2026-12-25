"""An artificial knee slice with a subtle cartilage defect, used as the example.

Everything is drawn from simple shapes, noise and simulated coils. No patient data
is used, so the result can be shared freely. It illustrates SDR but is not evidence
for it: a variant can show a cartilage finding here even without the drawn defect.
"""

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

from .data import IMAGE_SIZE as N
from .data import Sample, check_sample
from .physics import fft2c, ifft2c

UP = 4  # shapes are drawn at 4x resolution to get smooth edges

# Outlines in display coordinates (x, y) of the 320 x 320 image, coronal view
LEG = [(22, -30), (20, 60), (30, 130), (34, 180), (40, 250), (52, 350), (268, 350),
       (282, 250), (288, 180), (292, 130), (300, 60), (298, -30)]
MUSCLES = [
    [(38, -30), (36, 50), (52, 100), (70, 108), (98, 60), (112, 0), (112, -30)],
    [(208, -30), (208, 0), (222, 60), (250, 106), (270, 96), (284, 50), (282, -30)],
    [(56, 235), (58, 290), (68, 350), (116, 350), (110, 290), (88, 236), (70, 222)],
    [(206, 350), (212, 290), (230, 240), (240, 236), (240, 290), (232, 350)],
    [(262, 240), (258, 290), (252, 350), (262, 350), (272, 290), (272, 245)],
]
FEMUR = [(130, -30), (129, 30), (116, 75), (90, 104), (78, 130), (84, 153), (106, 162), (132, 159),
         (147, 146), (151, 130), (161, 123), (171, 130), (175, 146), (190, 159), (216, 161),
         (238, 152), (243, 130), (232, 104), (206, 75), (193, 30), (192, -30)]
TIBIA = [(80, 184), (100, 180), (135, 181), (150, 178), (155, 170), (161, 175), (167, 170),
         (172, 178), (188, 181), (222, 180), (241, 185), (243, 200), (228, 222), (208, 252),
         (200, 300), (198, 350), (124, 350), (122, 300), (112, 252), (94, 224), (78, 202)]
FIBULA = [(236, 214), (250, 206), (262, 214), (262, 236), (254, 262), (252, 350), (238, 350),
          (240, 262), (234, 236)]
MENISCI = [[(77, 163), (77, 181), (110, 172)], [(244, 163), (244, 181), (211, 172)]]
JOINT = [(80, 146), (106, 156), (134, 154), (150, 130), (161, 122), (172, 130), (188, 154), (216, 156),
         (242, 146), (246, 172), (240, 188), (190, 185), (161, 180), (132, 185), (82, 188), (75, 172)]
# Subtle defect of the femoral cartilage: two short parallel cracks, slightly darker than cartilage
DEFECT = [[(119.5, 162.5), (119.5, 168.5)], [(124, 162.2), (124, 168.2)]]

# Relative signal of a proton density image without fat suppression
SIGNAL = dict(fat=0.88, muscle=0.34, marrow=0.70, cortex=0.05, cartilage=0.50, fluid=0.62,
              fibre=0.08, meniscus=0.07, defect=0.28, skin=0.35)


def _curve(points, steps=12):
    """Closed Catmull-Rom spline."""
    p = np.asarray(points, float)
    a, b, c, d = np.roll(p, 1, 0), p, np.roll(p, -1, 0), np.roll(p, -2, 0)
    t = np.linspace(0, 1, steps, endpoint=False)[:, None, None]
    q = 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)
    return q.transpose(1, 0, 2).reshape(-1, 2)


def _mask(points, grow=0.0, blur=0.5, smooth=True):
    """Soft mask of a shape; ``grow`` widens (or narrows) it by some pixels."""
    q = _curve(points) if smooth else np.asarray(points, float)
    xy = [tuple(v) for v in q * UP]
    image = Image.new("L", (N * UP, N * UP))
    draw = ImageDraw.Draw(image)
    draw.polygon(xy, fill=255)
    if grow:
        draw.line(xy + xy[:2], fill=255 if grow > 0 else 0, width=int(2 * abs(grow) * UP), joint="curve")
    image = image.filter(ImageFilter.GaussianBlur(blur * UP)).resize((N, N), Image.BOX)
    return np.asarray(image, float) / 255


def _band(points, width):
    """Soft mask of a line, used for ligaments and septa."""
    image = Image.new("L", (N * UP, N * UP))
    ImageDraw.Draw(image).line([(x * UP, y * UP) for x, y in points], fill=255,
                               width=int(width * UP), joint="curve")
    image = image.filter(ImageFilter.GaussianBlur(0.6 * UP)).resize((N, N), Image.BOX)
    return np.asarray(image, float) / 255


def _texture(rng, sx, sy):
    """Unit-variance noise with a correlation length of about sx, sy pixels."""
    fy, fx = np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N), indexing="ij")
    noise = np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N)))
                         * np.exp(-2 * np.pi**2 * ((fx * sx) ** 2 + (fy * sy) ** 2))).real
    return noise / noise.std()


def _warp(x, rng, amount=2.2):
    """Bend the image smoothly, so that outlines look less regular."""
    grid = torch.stack(torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")[::-1], -1).double()
    shift = np.stack([_texture(rng, 14, 14) + 0.25 * _texture(rng, 5, 5) for _ in range(2)], -1)
    grid = (grid + amount * torch.from_numpy(shift)) / (N - 1) * 2 - 1
    return torch.nn.functional.grid_sample(torch.from_numpy(x)[None, None], grid[None], mode="bicubic",
                                           padding_mode="border", align_corners=True)[0, 0].numpy()


def _lines(rng, sx, sy, width=0.10):
    """Thin branching lines (0 to 1), used for septa and trabeculae."""
    return np.exp(-(_texture(rng, sx, sy) / width) ** 2 / 2)


def draw_knee(rng, defect=True, s=SIGNAL):
    """Magnitude image in display orientation."""
    fine, coarse = _texture(rng, 0.8, 1.1), _texture(rng, 11, 11)
    x = np.zeros((N, N))

    def paint(mask, value):
        nonlocal x
        x = x * (1 - mask) + value * mask

    paint(_mask(LEG), s["skin"])
    paint(_mask(LEG, -2.0), s["fat"] * (1 + 0.05 * coarse) * (1 - 0.40 * _lines(rng, 9, 4)))
    for m in MUSCLES:
        paint(_mask(m, 0.6, blur=0.7), s["cortex"] * 3)
        streaks = _lines(rng, 2.2, 22, 0.16)
        paint(_mask(m, -0.6, blur=0.7), s["muscle"] * (1 + 0.07 * coarse + 0.05 * fine) + 0.26 * streaks)
    paint(_mask(JOINT, blur=0.8), s["fluid"] * (1 + 0.05 * coarse))
    notch = [(150, 134), (161, 124), (172, 134), (174, 150), (168, 166), (154, 166), (148, 150)]
    paint(_mask(notch, blur=1), s["fat"] * 0.75 * (1 - 0.35 * _lines(rng, 3, 3)))
    near = np.zeros((N, N))
    near[140:192, 82:240] = 1
    near[:, 150:173] = 0
    near = np.asarray(Image.fromarray((near * 255).astype("uint8")).filter(ImageFilter.GaussianBlur(3)), float) / 255
    shaft = np.clip((np.abs(np.arange(N) - 168) - 62) / 60, 0, 1)[:, None]  # thicker cortex away from the joint
    for bone in (FEMUR, TIBIA, FIBULA):
        if bone is not FIBULA:
            paint(_mask(bone, 4.0) * near, s["cartilage"] * (1 + 0.04 * coarse))
        paint(_mask(bone, 0.8), s["cortex"])
        marrow = s["marrow"] * (1 + 0.07 * coarse + 0.05 * _texture(rng, 3, 5) + 0.035 * fine)
        inner = _mask(bone, -0.8) * (1 - shaft) + _mask(bone, -3.4) * shaft
        paint(inner, marrow * (1 - 0.14 * _lines(rng, 1.5, 4)))
    # Scars of the growth plates
    paint(_band([(88, 118), (108, 111), (130, 115), (160, 108), (190, 115), (214, 111), (234, 118)], 1.3) * 0.5, s["cortex"])
    paint(_band([(86, 209), (110, 216), (135, 212), (160, 216), (190, 212), (214, 216), (234, 208)], 1.3) * 0.5, s["cortex"])
    for line in ([(104, 171), (120, 171), (143, 167)], [(179, 167), (200, 171), (218, 171)]):
        paint(_band(line, 1.0) * 0.5, s["fluid"] * 1.3)
    if defect:
        for line in DEFECT:
            paint(_band(line, 1.4), s["defect"])
    for m in MENISCI:
        paint(_mask(m, 0.6, smooth=False), s["meniscus"])
    paint(_band([(172, 134), (166, 150), (158, 170)], 5) * 0.8, s["fibre"] * 2.5)     # ACL
    paint(_band([(152, 135), (154, 146), (159, 154)], 6) * 0.9, s["fibre"])           # PCL
    paint(_band([(77, 116), (72, 150), (73, 185), (83, 226)], 2.6), s["fibre"])       # MCL
    paint(_band([(246, 120), (252, 150), (254, 180), (252, 207)], 2.6), s["fibre"])   # LCL
    paint(_band([(259, 60), (264, 130), (260, 185), (244, 198)], 2.0), s["fibre"])    # iliotibial band
    for x0, y0, q in ((58, 150, 1.8), (274, 215, 1.6), (56, 205, 1.6), (277, 130, 1.5)):  # vessels
        paint(_mask([(x0 - q, y0), (x0, y0 - q), (x0 + q, y0), (x0, y0 + q)]), s["cortex"] * 2)
    return np.clip(_warp(x, rng), 0, None)


def simulate_coils(n_coils=16):
    """Smooth complex sensitivities of coils on a ring, normalised to sum(|maps|^2) = 1."""
    yy, xx = np.meshgrid(np.linspace(-1, 1, N), np.linspace(-1, 1, N), indexing="ij")
    maps = []
    for k in range(n_coils):
        a = 2 * np.pi * k / n_coils
        dx, dy = xx - 1.1 * np.cos(a), yy - 1.1 * np.sin(a)
        maps.append(np.exp(1j * (np.arctan2(dy, dx) + a)) / (dx**2 + dy**2 + 0.08))
    maps = np.stack(maps)
    return torch.from_numpy(maps / np.sqrt((np.abs(maps) ** 2).sum(0))).to(torch.complex64)


def make_mask(acceleration, centre, seed=0):
    """Fully sampled centre plus random lines, denser near the centre and without large gaps."""
    rng = np.random.default_rng(seed)
    n = round(N / acceleration) - centre
    k = np.linspace(-1, 1, N)
    density = np.where(np.abs(np.arange(N) - N // 2 + 0.5) < centre / 2, 0, (1 - 0.6 * np.abs(k)))
    cdf = np.cumsum(density) / density.sum()
    mask = torch.zeros(N)
    mask[N // 2 - centre // 2 : N // 2 + centre // 2] = 1
    mask[np.searchsorted(cdf, (np.arange(n) + rng.uniform(0.1, 0.9, n)) / n)] = 1  # one line per bin
    return mask


def tv_reconstruction(kspace, maps, mask, weight, n_iter=1200):
    """Compressed sensing: min 0.5 |Ax - y|^2 + weight * TV(x), Chambolle-Pock algorithm."""
    def grad(x):
        return torch.stack([torch.roll(x, -1, 0) - x, torch.roll(x, -1, 1) - x])

    def div_t(p):
        return torch.roll(p[0], 1, 0) - p[0] + torch.roll(p[1], 1, 1) - p[1]

    x = (maps.conj() * ifft2c(kspace)).sum(0)
    z, p, q = x.clone(), torch.zeros(2, N, N, dtype=x.dtype), torch.zeros_like(kspace)
    tau = sigma = 1 / 3  # operator norm is at most sqrt(1 + 8)
    for _ in range(n_iter):
        p = p + sigma * grad(z)
        p = p / (p.abs().pow(2).sum(0).sqrt() / weight).clamp(min=1)
        q = (q + sigma * (fft2c(maps * z) * mask - kspace)) / (1 + sigma)
        new = x - tau * (div_t(p) + (maps.conj() * ifft2c(q * mask)).sum(0))
        z, x = 2 * new - x, new
    return x


def make_sample(defect=True, acceleration=6, centre=16, noise=0.008, tv=0.002, n_iter=1200, seed=0):
    """Draw the knee, simulate the measurement and reconstruct it (a few seconds on a CPU)."""
    rng = np.random.default_rng(seed)
    magnitude = draw_knee(rng, defect)
    yy, xx = np.meshgrid(np.linspace(-1, 1, N), np.linspace(-1, 1, N), indexing="ij")
    magnitude *= 1 + 0.12 * (xx**2 + 0.5 * yy**2)  # brighter close to the coils
    phase = 0.6 * xx - 0.4 * yy + 0.5 * xx * yy + 0.3 * xx**2
    image = torch.from_numpy(magnitude * np.exp(1j * phase)).to(torch.complex64)
    image = image + noise * torch.randn(N, N, dtype=image.dtype, generator=torch.Generator().manual_seed(seed))
    image = image / torch.quantile(image.abs(), 0.99)
    margin = np.array([7.75, 3.85]) / N
    corners = np.asarray(DEFECT, float).reshape(-1, 2) / N
    lo, hi = corners.min(0) - margin, corners.max(0) + margin
    sample = Sample(name="synthetic_knee", maps=simulate_coils(), image=image.flip(0),
                    boxes=torch.tensor([[*(lo + hi) / 2, *(hi - lo)]]) if defect else None,
                    labels=torch.tensor([1]) if defect else None)
    sample.undersample(make_mask(acceleration, centre))
    sample.init_recon = tv_reconstruction(sample.kspace, sample.maps, sample.mask, tv, n_iter)
    check_sample(sample)
    return sample
