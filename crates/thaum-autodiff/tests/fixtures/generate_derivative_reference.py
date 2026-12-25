"""Independent exponential references on exact f32/f64 inputs; standard library only."""
from decimal import Decimal, localcontext
from pathlib import Path
import struct


def f32(value):
    return struct.unpack('f', struct.pack('f', value))[0]


cases = {
    'f32': [(-104, 1e8), (-104, -1e8), (-100, 1e30), (-90, 1e30),
            (-180, 3e38), (-200, 3e38), (-1000, -3e38), (0, 3e38),
            (80, 1e-30), (88, 1e-30), (88, 1e30), (-90, 1.0),
            (-104, 0.0), (1, 1.0)],
    'f64': [(-800, 1e300), (-800, -1e300), (-740, 1e300), (-720, 1e300),
            (-1000, 1e300), (-1400, 1e300), (-1500, -1e300),
            (-745, 1.0), (-744, 1.0), (-710, 1.0), (0, 1e300),
            (709.75, 1e-300), (709.75, 1e300), (700, 1e-300),
            (-800, 0.0), (1, 1.0)],
}
lines = ['# precision x seed exp(x) exp(x)*seed',
         '# 80-digit Decimal.exp on exact binary inputs; Rust rounds reference decimals.']
with localcontext() as context:
    context.prec = 80
    for precision, inputs in cases.items():
        convert = f32 if precision == 'f32' else float
        for x, seed in inputs:
            x, seed = convert(x), convert(seed)
            value = Decimal.from_float(x).exp()
            tangent = value * Decimal.from_float(seed)
            lines.append(f'{precision} {x:.17e} {seed:.17e} {value:.60e} {tangent:.60e}')
Path(__file__).with_name('derivative_reference.txt').write_text('\n'.join(lines) + '\n')
