"""Exact two-dimensional lattice reduction for integral Gram matrices."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Basis:
    """A pair of integer columns in the original coordinates."""

    first: tuple[int, int]
    second: tuple[int, int]

    def gram(self, a: int, b: int, c: int) -> tuple[int, int, int]:
        """Return the new Gram upper triangle, in the order 11, 12, 22."""
        x, y = self.first
        z, w = self.second
        return (
            a*x*x + 2*b*x*y + c*y*y,
            a*x*z + b*(x*w + y*z) + c*y*w,
            a*z*z + 2*b*z*w + c*w*w,
        )

    def certifies(self, a: int, b: int, c: int) -> bool:
        """Verify the matrix, basis shape, determinant and reduced inequalities."""
        if not _valid(a, b, c):
            return False
        for v in (self.first, self.second):
            if type(v) is not tuple or len(v) != 2 or any(type(t) is not int for t in v):
                return False
        x, y = self.first
        z, w = self.second
        if abs(x*w-y*z) != 1:
            return False
        u, d, v = self.gram(a, b, c)
        return 2*abs(d) <= u <= v


def _valid(a, b, c):
    return all(type(t) is int for t in (a, b, c)) and a > 0 and a*c > b*b


def reduce_gram(a: int, b: int, c: int) -> Basis:
    """Gauss reduce the positive definite Gram matrix ((a,b),(b,c)).

    >>> out = reduce_gram(1, 23, 534)
    >>> out
    Basis(first=(1, 0), second=(-23, 1))
    >>> out.gram(1, 23, 534)
    (1, 0, 5)
    >>> out.certifies(1, 23, 534)
    True
    """
    if not _valid(a, b, c):
        raise ValueError("expected integer a,b,c with a > 0 and a*c > b*b")
    x, y, z, w = 1, 0, 0, 1
    while True:
        if c < a:
            a, c = c, a
            x, y, z, w = z, w, x, y
        if 2*abs(b) <= a:
            return Basis((x, y), (z, w))
        # Exact nearest integer; in a tie choose the larger integer.
        t = (2*b+a)//(2*a)
        z, w = z-t*x, w-t*y
        c, b = c-2*t*b+t*t*a, b-t*a
