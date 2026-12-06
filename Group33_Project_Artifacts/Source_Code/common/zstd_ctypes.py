"""ZSTD compression through the system library (libzstd) via ctypes.

Where libzstd is not installed, as on native Windows, the `zstandard` pip package is used instead.
"""
import ctypes
import ctypes.util

_lib = None
for name in ("libzstd.so.1", ctypes.util.find_library("zstd")):
    if not name:
        continue
    try:
        _lib = ctypes.CDLL(name)
        break
    except OSError:
        pass

if _lib is not None:
    _lib.ZSTD_compressBound.restype = ctypes.c_size_t
    _lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
    _lib.ZSTD_compress.restype = ctypes.c_size_t
    _lib.ZSTD_compress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    _lib.ZSTD_decompress.restype = ctypes.c_size_t
    _lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    _lib.ZSTD_isError.restype = ctypes.c_uint
    _lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    _lib.ZSTD_versionString.restype = ctypes.c_char_p

    # Returns the libzstd version string, e.g. "1.5.5"
    def version() -> str:
        return _lib.ZSTD_versionString().decode()

    # Compresses a byte buffer in one shot at the given level
    def compress(data: bytes, level: int = 3) -> bytes:
        data = bytes(data)
        bound = _lib.ZSTD_compressBound(len(data))
        dst = ctypes.create_string_buffer(bound)
        n = _lib.ZSTD_compress(dst, bound, data, len(data), level)
        if _lib.ZSTD_isError(n):
            raise RuntimeError("ZSTD_compress failed")
        return dst.raw[:n]

    # Decompresses a buffer whose original size is known
    def decompress(data: bytes, original_size: int) -> bytes:
        data = bytes(data)
        dst = ctypes.create_string_buffer(max(original_size, 1))
        n = _lib.ZSTD_decompress(dst, original_size, data, len(data))
        if _lib.ZSTD_isError(n):
            raise RuntimeError("ZSTD_decompress failed")
        return dst.raw[:n]
else:
    try:
        import zstandard as _zstandard
    except ImportError:
        raise ImportError("ZSTD not found: install the system library (apt install libzstd1, brew install zstd) "
                          "or the Python package (pip install zstandard)") from None

    # Returns the version of the zstandard package, marked so results can be told apart
    def version() -> str:
        return "zstandard-py " + _zstandard.__version__

    # Compresses a byte buffer in one shot at the given level
    def compress(data: bytes, level: int = 3) -> bytes:
        return _zstandard.ZstdCompressor(level=level).compress(bytes(data))

    # Decompresses a buffer whose original size is known
    def decompress(data: bytes, original_size: int) -> bytes:
        return _zstandard.ZstdDecompressor().decompress(bytes(data), max_output_size=original_size)
