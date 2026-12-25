"""Independent conversion vectors from exact physical scales and offsets."""
from fractions import Fraction as F
from pathlib import Path
import struct

ROOT = Path(__file__).parent

def value(bits, precision):
    return struct.unpack('!f' if precision == 32 else '!d', bits.to_bytes(precision // 8, 'big'))[0]

def rounded_positive(x, precision):
    infinity = 0x7f800000 if precision == 32 else 0x7ff0000000000000
    low, high = 0, infinity
    while low + 1 < high:
        mid = (low + high) // 2
        v = F(value(mid, precision))
        if v <= x:
            low = mid
        else:
            high = mid
    v = F(value(low, precision))
    return low, low if v == x else high

def rounded(x, precision):
    sign = 1 << (precision-1)
    if x == 0:
        return sign, 0
    if x > 0:
        return canonical(*rounded_positive(x, precision),precision)
    low, high = rounded_positive(-x, precision)
    return canonical(high | sign, low | sign,precision)

def canonical(low,high,precision):
    sign=1 << (precision-1)
    return (sign if low & (sign-1)==0 else low,0 if high & (sign-1)==0 else high)

# Exact decimals and unit factors, including affine offsets and compound scales.
conversions = [
    ('Length','1.99 cm',F('1.99')/100),
    ('Length','1 in',F(127,5000)),
    ('Length','3 ft',F(3)*F(381,1250)),
    ('Velocity','0.1 cm/min',F(1,60000)),
    ('Volume','1 qm^3',F(1,10**90)),
    ('Volume','1 Qm^3',F(10**90)),
    ('Temperature','20 degC',F(29315,100)),
    ('Temperature','-273.15 degC',F(0)),
    ('Temperature','-173.15 degC',F(100)),
    ('Temperature','-272.15 degC',F(1)),
    ('Temperature','-274.15 degC',F(-1)),
    ('Temperature','-273150 mdegC',F(0)),
    ('Temperature','-273.15e30 qdegC',F(0)),
    ('Temperature','-273.15e-30 QdegC',F(0)),
    ('Temperature','-273.14999999999999999999 degC',F(1,10**20)),
    ('Temperature','-273.15000000000000000001 degC',-F(1,10**20)),
    ('TemperatureDifference','0.1 delta_mK',F(1,10000)),
    ('scalar','1e-1000',F(1,10**1000)),
    ('scalar','-1e1000',-F(10**1000)),
    ('scalar','0.10000000000000000000000000000000000000001',F('0.10000000000000000000000000000000000000001')),
]
for prefix,exponent in [('Q',30),('R',27),('Y',24),('Z',21),('E',18),('P',15),('T',12),('G',9),('M',6),('k',3),('h',2),('da',1),('d',-1),('c',-2),('m',-3),('u',-6),('n',-9),('p',-12),('f',-15),('a',-18),('z',-21),('y',-24),('r',-27),('q',-30)]:
    conversions.append(('Length',f'1 {prefix}m',F(10)**exponent))
rows = ['# precision|quantity|input|lower_bits|upper_bits']
for precision in [32,64]:
    for kind,text,x in conversions:
        lo,hi = rounded(x,precision)
        rows.append(f'{precision}|{kind}|{text}|{lo:x}|{hi:x}')
ROOT.joinpath('enclosure_conversion_reference.txt').write_text('\n'.join(rows)+'\n')
