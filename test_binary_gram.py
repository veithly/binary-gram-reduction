import math
import random
import unittest

from binary_gram import Basis, reduce_gram


def brute(a, b, c):
    # The two coordinate vectors separately give max(a,c) as an upper bound.
    # Q <= bound implies (ac-b^2)x^2 <= c*bound and similarly for y.
    det = a*c-b*b
    cap = max(a, c)
    xmax = math.isqrt(c*cap//det)
    ymax = math.isqrt(a*cap//det)
    points = sorted(
        (a*x*x+2*b*x*y+c*y*y, x, y)
        for x in range(-xmax, xmax+1)
        for y in range(-ymax, ymax+1) if x or y
    )
    u, x, y = points[0]
    return u, next(v for v, z, w in points if x*w != y*z)


class TestReduction(unittest.TestCase):
    def test_oracle(self):
        for a in range(1, 15):
            for c in range(1, 15):
                t = math.isqrt(a*c-1)
                for b in range(-t, t+1):
                    out = reduce_gram(a, b, c)
                    self.assertTrue(out.certifies(a, b, c))
                    self.assertEqual(out.gram(a, b, c)[::2], brute(a, b, c))

    def test_big_arithmetic(self):
        t = 10**800 + 34567
        for sign in [-1, 1]:
            g = (1, sign*t, t*t+1)
            out = reduce_gram(*g)
            self.assertEqual(out.gram(*g), (1, 0, 1))
            self.assertTrue(out.certifies(*g))

    def test_ties(self):
        for b in [-1, 1]:
            self.assertEqual(reduce_gram(2, b, 2), Basis((1, 0), (0, 1)))

    def test_known_shear(self):
        rng = random.Random(1489)
        for _ in range(500):
            a = rng.randint(1, 10**6)
            c = rng.randint(a, a*30)
            b = rng.randint(-(a//2), a//2)
            t = rng.randint(-10**12, 10**12)
            g = (a, b+t*a, c+2*b*t+t*t*a)
            out = reduce_gram(*g)
            self.assertTrue(out.certifies(*g))
            u, d, v = out.gram(*g)
            self.assertEqual((u, abs(d), v), (a, abs(b), c))

    def test_rejections(self):
        for bad in [(1, 2, 4), (-1, 0, -1), (0, 0, 0), (True, 0, 1), (1, 0.0, 2)]:
            with self.assertRaises(ValueError):
                reduce_gram(*bad)
        for bad in [Basis((1, 0), (0, 2)), Basis((1, 0), (7, 1)),
                    Basis((1, 0), (False, 1)), Basis((1,), (1, 0))]:
            self.assertFalse(bad.certifies(1, 0, 1))
