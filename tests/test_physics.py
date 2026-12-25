import torch

from sdr.physics import MulticoilMRI, conjugate_gradient, fft2c, ifft2c


def cplx(*shape):
    return torch.randn(*shape, dtype=torch.complex128)


def make_physics(coils=4, size=16):
    maps = cplx(1, coils, size, size)
    maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    mask = (torch.rand(size) > 0.5).double().expand(1, 1, size, size)
    return MulticoilMRI(maps, mask)


def test_fft_is_unitary_and_centred():
    x = cplx(2, 16, 16)
    torch.testing.assert_close(ifft2c(fft2c(x)), x)
    torch.testing.assert_close(fft2c(x).norm(), x.norm())
    constant = fft2c(torch.ones(16, 16, dtype=torch.complex128)).abs()
    assert constant.argmax() == 8 * 16 + 8


def test_adjoint():
    physics = make_physics()
    x, y = cplx(1, 1, 16, 16), cplx(1, 4, 16, 16)
    left = torch.vdot(physics.forward(x).flatten(), y.flatten())
    right = torch.vdot(x.flatten(), physics.adjoint(y).flatten())
    torch.testing.assert_close(left, right)


def test_replace_measured_keeps_the_true_image():
    physics = make_physics()
    x = cplx(1, 1, 16, 16)
    torch.testing.assert_close(physics.replace_measured(x, physics.forward(x)), x)


def test_conjugate_gradient_solves_real_system():
    a = torch.randn(8, 8, dtype=torch.float64)
    a = a @ a.T + 8 * torch.eye(8, dtype=torch.float64)
    x = torch.randn(8, 1, dtype=torch.float64)
    solution = conjugate_gradient(lambda z: a @ z, a @ x, torch.zeros_like(x), n_iter=20, eps=1e-12)
    torch.testing.assert_close(solution, x)


def test_conjugate_gradient_accepts_exact_start():
    x = cplx(1, 1, 8, 8)
    assert torch.equal(conjugate_gradient(lambda z: 2 * z, 2 * x, x), x)
