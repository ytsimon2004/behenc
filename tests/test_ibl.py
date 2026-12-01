import importlib.util

import pytest

import behenc.ibl as ibl

HAS_NEURENCODING = importlib.util.find_spec('neurencoding') is not None


def test_exposes_upstream_url():
    assert ibl.NEURENCODING_URL == 'https://github.com/int-brain-lab/neurencoding'


def test_private_names_are_not_forwarded():
    with pytest.raises(AttributeError):
        ibl._not_a_real_name


@pytest.mark.skipif(HAS_NEURENCODING, reason='neurencoding is installed')
def test_missing_upstream_explains_how_to_install():
    with pytest.raises(ImportError) as e:
        ibl.DesignMatrix

    message = str(e.value)
    assert 'pip install neurencoding' in message
    assert ibl.NEURENCODING_URL in message
    assert 'DesignMatrix' in message


@pytest.mark.skipif(not HAS_NEURENCODING, reason='needs the ibl extra')
def test_forwards_to_upstream():
    assert ibl.DesignMatrix is not None
