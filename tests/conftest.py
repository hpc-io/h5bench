import os
import sys
import json
import glob
import types
import shutil

# The driver lives in src/ and imports its sibling modules by bare name, and
# src/h5bench_configuration.py is generated from its .in template by CMake.
# Make both work when the tests run against a plain source checkout, so the
# argument-shaping unit tests do not need a build. Done here rather than in a
# test module so it does not depend on module import order.
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')

if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

try:
    import h5bench_configuration  # noqa: F401
except ModuleNotFoundError:
    _stub = types.ModuleType('h5bench_configuration')
    _stub.__install__ = ''
    sys.modules['h5bench_configuration'] = _stub

HDF5_DIR = os.getenv('HDF5_DIR')
ABT_DIR = os.getenv('ABT_DIR')
ASYNC_DIR = os.getenv('ASYNC_DIR')


def pytest_configure(config):
    samples = glob.glob('../samples/*.json')

    for sample in samples:
        file = os.path.basename(sample)

        shutil.copyfile(sample, file)

        with open(file, 'r') as f:
            data = json.load(f)

            paths = []
            preloads = []

            has_async_vol = False

            if ASYNC_DIR:
                paths.append('/'.join([ASYNC_DIR, 'lib']))
                preloads.append('/'.join([ASYNC_DIR, 'lib', 'libh5async.so']))

                has_async_vol = True

            if ABT_DIR:
                paths.append('/'.join([ABT_DIR, 'lib']))
                preloads.append('/'.join([ABT_DIR, 'lib', 'libabt.so']))

            if HDF5_DIR:
                paths.append('/'.join([HDF5_DIR, 'lib']))
                preloads.append('/'.join([HDF5_DIR, 'lib', 'libhdf5.so']))

            data['vol']['library'] = ':'.join(paths)
            data['vol']['preload'] = ':'.join(preloads)

            if has_async_vol:
                data['vol']['path'] = '/'.join([ASYNC_DIR, 'lib'])

            with open(file, 'w') as f:
                json.dump(data, f, indent=4, sort_keys=False)
