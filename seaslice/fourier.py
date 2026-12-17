"""Orthonormal real Fourier transforms. The optional matrix implementation
uses the identical DFT definition on hosts where cuFFT cannot create plans.
"""
from functools import lru_cache
import math
import os
import torch

MATRIX = os.getenv('SEASLICE_FOURIER') == 'matrix'


@lru_cache(maxsize=24)
def _basis(n, half, device):
    k = torch.arange(n, device=device, dtype=torch.float64)
    freq = k[:n//2+1] if half else k
    angle = (-2 * math.pi / n) * k[:, None] * freq[None, :]
    return (torch.polar(torch.ones_like(angle), angle) / math.sqrt(n)).to(torch.complex64)


def rfft2(x, norm='ortho'):
    if not MATRIX:
        return torch.fft.rfft2(x, norm=norm)
    assert norm == 'ortho' and x.dtype==torch.float32
    h,w=x.shape[-2:]
    a=_basis(w,True,x.device)
    b=_basis(h,False,x.device)
    tmp=torch.complex(x @ a.real, x @ a.imag)
    return b @ tmp


@lru_cache(maxsize=24)
def _inverse_rows(w, device):
    # DC and, for even widths, Nyquist have no separate conjugate partner.
    a=_basis(w,True,device).conj().T.contiguous()
    m=torch.full((a.size(0),1),2.,device=device)
    m[0]=1
    if w%2==0:
        m[-1]=1
    a=a*m
    return torch.cat((a.real,-a.imag),dim=0)


def irfft2(x, s, norm='ortho'):
    if not MATRIX:
        return torch.fft.irfft2(x,s=s,norm=norm)
    assert norm=='ortho' and x.dtype==torch.complex64
    h,w=s
    assert x.shape[-2:]==(h,w//2+1)
    tmp=_basis(h,False,x.device).conj() @ x
    return torch.cat((tmp.real,tmp.imag),dim=-1) @ _inverse_rows(w,x.device)
