import math, random
from fractions import Fraction as F
from pathlib import Path
rng=random.Random(421)
cases=[(1e308,1e-308,1.0,0.0),(1e308,1e308,1e308,1e308),(1e-308,1e-308,1e-308,-1e-308),(1+2**-27,1.0,1-2**-27,1.0),(math.ulp(0.0),0.0,1.0,0.0)]
for i in range(80):
    values=[math.ldexp(rng.uniform(0.5,1.0)*rng.choice([-1,1]),rng.choice([-1073,-1021,-1000,-500,0,500,1000,1023])) for _ in range(4)]
    cases.append(values)
def rounded(v):
    try: return float(v)
    except OverflowError: return math.inf if v>0 else -math.inf
out=['# a b c d product_re product_im quotient_re quotient_im', '# Exact rational arithmetic on binary64 inputs, rounded once using Python Fraction -> float.']
for raw in cases:
    a,b,c,d=map(F,raw)
    den=c*c+d*d
    results=[a*c-b*d,a*d+b*c,(a*c+b*d)/den,(b*c-a*d)/den]
    out.append(' '.join(format(x,'.17e') for x in list(raw)+list(map(rounded,results))))
Path(__file__).with_name('complex_reference.txt').write_text('\n'.join(out)+'\n')
