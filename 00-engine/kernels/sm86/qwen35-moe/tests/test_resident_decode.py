"""Compare fused HC outputs to the three original kernels on the same Q8_0 rows."""
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

from sass_emu import Kernels, Memory

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'tools/sass-toolchain'))
import sm86_emu


def build_and_check(directory):
    obj = directory / 'kernels.o'
    subprocess.run(['make', '-s', f'BUILD={directory}', 'SASS_DEFINES=-DQ4_RESIDENT_DECODE',
                    str(obj)], check=True)
    check(obj)


class Bounds(Memory):
    def read(self, va, n):
        assert any(a <= va and va+n <= b for a, b in self.inputs), (hex(va), n)
        return super().read(va, n)


def check(obj):
    compare(sm86_emu.Kernels.from_object(obj, sm86_emu.DENSE_MACRO_FILES), 104, batch=1)
    compare(Kernels.from_object(obj), 104-4, batch=1)
    compare(sm86_emu.Kernels.from_object(obj, sm86_emu.DENSE_MACRO_FILES), 104, batch=2)
    compare(Kernels.from_object(obj), 104-4, batch=2)
    print('Resident SASS: Q8 HC down + SiLU and raw injection match stock bits (batch=1,2)')


def compare(k, regs, batch=1):
    rng = np.random.default_rng(71 + batch)
    m = Bounds()
    m.top = (1 << 32) - 16384

    def put(data):
        p = m.alloc(data.nbytes)
        m.put(p, data)
        return p

    x = put(rng.standard_normal((batch, 8192)).astype('<f4'))
    weights = rng.integers(256, size=(260, 256, 34), dtype='u1')
    weights[:, :, :2] = rng.uniform(-.002, .002, (260, 256)).astype('<f2').view('u1').reshape(260, 256, 2)
    down, inject = put(weights[:256]), put(weights[256:])
    inputs = [(x, x + batch * 32768), (down, down + 256 * 8704), (inject, inject + 4 * 8704)]
    lo_bytes = batch * 1024
    inj_bytes = batch * 16
    lo, inj = m.alloc(lo_bytes), m.alloc(inj_bytes)
    tiles = [0, 31, 63]
    m.inputs = inputs + [(lo, lo + lo_bytes)]
    for w, out, rows, blocks in ((down, lo, 256, tiles), (inject, inj, 4, [0])):
        args = struct.pack('<3Q4I', w, x, out, rows, 8192, 8704, 0)
        k.launch('k_gemv_q8_1w', (rows // 4, batch), 128, args, m, regs=64,
                 ctas=[(i, b, 0) for b in range(batch) for i in blocks])
    k.launch('k_hc_down_silu', (batch,), 256, struct.pack('<QIf', lo, batch * 256, .25), m, regs=32)
    ref = Memory.read(m, lo, lo_bytes), Memory.read(m, inj, inj_bytes)

    m.inputs = inputs
    args = struct.pack('<5Q', down, x, lo, inject, inj)
    order = [(i * 2 + j, b, 0) for b in range(batch) for i in (64, *tiles) for j in (1, 0)]
    m.write(lo - 16, b'X' * 16 + bytes(lo_bytes) + b'X' * 16)
    m.write(inj - 16, b'X' * 16 + bytes(inj_bytes) + b'X' * 16)
    k.launch('k_resident_hc_q8', (130, batch), 64, args, m, regs=regs, shmem=1024, ctas=order)
    for p, values in zip((lo, inj), ref):
        assert Memory.read(m, p - 16, len(values) + 32) == b'X' * 16 + values + b'X' * 16


if __name__ == '__main__':
    check(Path(sys.argv[1]))
