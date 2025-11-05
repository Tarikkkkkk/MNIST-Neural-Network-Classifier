import numpy as np
import struct


def load_data(path):
    """Load MNIST image or label data from a local .idx file."""
    with open(path, 'rb') as file:
        magic_num, num_item = struct.unpack(">II", file.read(8))
        if magic_num == 2051:
            rows, columns = struct.unpack(">II", file.read(8))
            data = np.frombuffer(file.read(), dtype=np.uint8).reshape(num_item, rows * columns)
        elif magic_num == 2049:
            data = np.frombuffer(file.read(), dtype=np.uint8)
        else:
            raise ValueError(f"Invalid magic number {magic_num} in file {path}")
    return data


def load_mnist():
    x_train = load_data("train-images.idx3-ubyte")
    y_train = load_data("train-labels.idx1-ubyte")
    x_test = load_data("t10k-images.idx3-ubyte")
    y_test = load_data("t10k-labels.idx1-ubyte")

    x_train = x_train.reshape(-1, 784).astype(np.float32) / 255.0
    x_test  = x_test.reshape(-1, 784).astype(np.float32) / 255.0

    return x_train, y_train, x_test, y_test
