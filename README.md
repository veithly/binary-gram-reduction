# binary-gram-reduction

Exact Gauss reduction of positive definite 2-by-2 integer Gram matrices.
No dependencies beyond Python 3.9+. Inputs are the upper triangle in order
11, 12, 22, so the quadratic form is **a x² + 2 b xy + c y²**. Values
must be ordinary integers with a > 0 and ac > b².

~~~pycon
>>> from binary_gram import reduce_gram
>>> result = reduce_gram(5, 21, 90)
>>> result
Basis(first=(-4, 1), second=(1, 0))
>>> result.gram(5, 21, 90)
(2, 1, 5)
>>> result.certifies(5, 21, 90)
True

~~~

The returned pair consists of column vectors in the *input* basis.
Use the first for a shortest nonzero vector, or both for the two successive
minimum squared lengths. Tied vectors need not be canonical. The small
verifier checks a determinant of ±1 and the reduced Gram inequalities
directly. The algorithm uses exact integer arithmetic throughout.

## Reasoning

Sort by length, then subtract a nearest-integer multiple of the first
column from the second until the reduced Gram entries (u,d,v) satisfy
2|d| ≤ u ≤ v. If 2|d| > u, the projection coefficient is strictly
closer to its nearest integer than to zero, so subtraction strictly
decreases the sum of the two positive integer squared lengths. Swaps
and subtractions are unimodular. This proves termination and preservation
of the lattice.

For any combination with nonzero coefficient j on the second column,
its squared length is at least v. When |j|=1 this follows from
u i² − 2|d||i| ≥ 0. For |j|≥2 complete the square to get the bound
j²(v−d²/u) ≥ 3v. Nonzero multiples of the first column have length
squared at least u. Thus the two reduced squared lengths are optimal.

Run:

~~~sh
python -B -m unittest -v
python -B -m doctest binary_gram.py README.md
~~~

The tests include exhaustive short-vector enumeration for all integral
positive definite inputs with diagonal entries from 1 to 14, random
shears, boundary cases, malformed certificates, and 800-digit inputs.
MIT licensed.
