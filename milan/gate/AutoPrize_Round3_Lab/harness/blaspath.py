from pathlib import Path
from ctypes.util import find_library
import sys,os
print(os.environ.get('BLAS_LIB') or next((str(x) for p in sys.path if p for x in Path(p,'scipy.libs').glob('*openblas-*.so*')),None) or find_library('openblas') or 'libopenblas.so')
