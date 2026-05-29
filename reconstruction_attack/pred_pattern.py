import numpy as np
from gmpy2 import mpz, popcount


class BinSequence:
    def __init__(self, value=0, length=0):
        self.x = mpz(value)
        self.len = length

    def copy(self):
        return BinSequence(self.x, self.len)

    def append_0(self):
        self.len += 1
        return self

    def append_1(self):
        self.x = self.x.bit_set(self.len)
        self.len += 1
        return self

    def all_bits_set(self):
        if self.len == 0:
            return False
        tmp = mpz(0)
        tmp = tmp.bit_set(self.len)
        return tmp == self.x + 1

    def to_array(self):
        array = np.zeros((self.len,))
        next_1 = self.x.bit_scan1(0)
        while next_1 is not None:
            array[next_1] = 1
            next_1 = self.x.bit_scan1(next_1 + 1)
        return array

    def to_mpz(self):
        return self.x

    def from_array(self, arr):
        for i in range(len(arr)):
            item = arr[i]
            if item == 1:
                self.x = self.x.bit_set(self.len)
            self.len += 1
        return self


def pred_distances(a, b):
    """Hamming distance between two binary prediction sequences (mpz values)."""
    return int(popcount(a ^ b))
