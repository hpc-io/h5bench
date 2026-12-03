#!/usr/bin/env python3
"""
Unit tests for the E3SM argument shaping in ``src/h5bench.py``.

The driver used to append a hardcoded ``-a hdf5 -x blob`` after the
user-supplied configuration, which made the bundled multi-dataset driver
(``-a hdf5_md``, implemented in ``e3sm/src/drivers/e3sm_io_driver_hdf5_md.cpp``)
unreachable. These tests assert the argv the driver *builds*; no e3sm_io binary
is invoked and no MPI, HDF5 or network access is required.
"""

import os
import subprocess

import pytest

import h5bench as _h5bench


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """An H5bench instance rooted in tmp_path, with no real subprocess."""
    monkeypatch.setenv('SHELL', '/bin/bash')
    monkeypatch.chdir(tmp_path)

    cfg = tmp_path / 'dummy.json'
    cfg.write_text('{}')

    instance = _h5bench.H5bench(str(cfg))
    instance.directory = str(tmp_path)
    instance.mpi = 'mpirun -np 1'
    instance.vol_environment = dict(os.environ)

    os.makedirs(tmp_path / 'e3sm-run', exist_ok=True)

    # Pretend the binary exists, and record argv instead of running it.
    monkeypatch.setattr(instance, 'is_available', lambda executable: '/fake/' + executable)

    recorded = {}

    class FakePopen:
        def __init__(self, arguments, **kwargs):
            recorded['argv'] = arguments
            self.returncode = 0

        def communicate(self):
            return (b'', b'')

    monkeypatch.setattr(subprocess, 'Popen', FakePopen)
    monkeypatch.setattr(instance, 'check_for_hdf5_error', lambda path: False)

    instance.recorded = recorded

    return instance


def _setup(**configuration):
    configuration.setdefault('map', 'map.dat')

    return {
        'benchmark': 'e3sm',
        'file': 'e3sm.h5',
        'configuration': configuration
    }


def _flag(argv, flag):
    """Return the value following ``flag`` in argv."""
    return argv[argv.index(flag) + 1]


def test_defaults_to_hdf5_blob(bench):
    """With no explicit -a/-x the driver keeps the historical default."""
    bench.run_e3sm('e3sm-run', _setup())

    argv = bench.recorded['argv']

    assert _flag(argv, '-a') == 'hdf5'
    assert _flag(argv, '-x') == 'blob'


def test_explicit_api_is_honored(bench):
    """-a hdf5_md must reach the binary instead of being overwritten."""
    bench.run_e3sm('e3sm-run', _setup(a='hdf5_md'))

    argv = bench.recorded['argv']

    assert _flag(argv, '-a') == 'hdf5_md'
    # hdf5_md only supports the canonical strategy, so it is implied.
    assert _flag(argv, '-x') == 'canonical'
    assert argv.count('-a') == 1
    assert argv.count('-x') == 1


def test_explicit_strategy_is_honored(bench):
    """An explicit strategy is passed through for the default API."""
    bench.run_e3sm('e3sm-run', _setup(x='canonical'))

    argv = bench.recorded['argv']

    assert _flag(argv, '-a') == 'hdf5'
    assert _flag(argv, '-x') == 'canonical'


def test_hdf5_md_rejects_non_canonical_strategy(bench):
    """e3sm_io would fail after job launch; fail before it instead."""
    with pytest.raises(SystemExit) as error:
        bench.run_e3sm('e3sm-run', _setup(a='hdf5_md', x='blob'))

    assert error.value.code == os.EX_USAGE
    assert 'argv' not in bench.recorded


def test_other_configuration_keys_still_passed(bench):
    """Shaping -a/-x must not drop the rest of the configuration."""
    bench.run_e3sm('e3sm-run', _setup(a='hdf5_md', k='', r='5'))

    argv = bench.recorded['argv']

    assert _flag(argv, '-r') == '5'
    assert argv[-1].endswith('map.dat')
