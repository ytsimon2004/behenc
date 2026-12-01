import numpy as np
import pytest

from behenc import persistence


@persistence.cache_class
class Cache:
    exp_date: str = persistence.field(validator=True, filename=True)
    name: str = persistence.field(validator=True, filename=True)
    alpha: float = persistence.field(validator=True)
    data: np.ndarray | None = None
    note: str = ''


@pytest.fixture
def cache() -> Cache:
    return Cache(exp_date='20260101', name='run0', alpha=1.0, data=np.arange(5))


def test_filename_uses_filename_fields(cache):
    assert persistence.filename(cache) == 'cache-Cache-20260101-run0'


def test_filename_omits_non_filename_fields(cache):
    assert '1.0' not in persistence.filename(cache)


def test_filename_from_class_is_a_glob(cache):
    assert persistence.filename(Cache) == 'cache-Cache-*-*'


def test_filename_kwargs_fill_in_fields():
    assert persistence.filename(Cache, exp_date='20260101') == 'cache-Cache-20260101-*'


def test_filename_kwargs_override_instance(cache):
    assert persistence.filename(cache, name='other') == 'cache-Cache-20260101-other'


def test_filename_prefix_and_callable():
    @persistence.cache_class(name='Run', splitter='_')
    class Prefixed:
        day: str = persistence.field(filename=True, filename_prefix='d')
        n: int = persistence.field(filename=lambda v: f'{v:03d}')

    assert persistence.filename(Prefixed(day='01', n=7)) == 'cache_Run_d01_007'


def test_validate_matching_instances(cache):
    other = Cache(exp_date='20260101', name='run0', alpha=1.0, data=np.arange(99))
    assert persistence.validate(cache, other)


def test_validate_ignores_non_validator_fields(cache):
    other = Cache(exp_date='20260101', name='run0', alpha=1.0, note='different')
    assert persistence.validate(cache, other)


def test_validate_rejects_differing_validator_field(cache):
    other = Cache(exp_date='20260101', name='run0', alpha=2.0)
    assert not persistence.validate(cache, other)


def test_validate_rejects_other_type(cache):
    assert not persistence.validate(cache, object())


def test_validate_compares_arrays_elementwise():
    @persistence.cache_class
    class ArrayCache:
        key: np.ndarray = persistence.field(validator=True)

    a = ArrayCache(key=np.arange(3))
    assert persistence.validate(a, ArrayCache(key=np.arange(3)))
    assert not persistence.validate(a, ArrayCache(key=np.arange(4)))


def test_custom_validator_callable():
    @persistence.cache_class
    class Tolerant:
        alpha: float = persistence.field(validator=lambda a, b: abs(a - b) < 0.1)

    assert persistence.validate(Tolerant(alpha=1.0), Tolerant(alpha=1.05))
    assert not persistence.validate(Tolerant(alpha=1.0), Tolerant(alpha=2.0))


def test_save_load_roundtrip(cache, tmp_path):
    path = persistence.save(cache, tmp_path / 'sub' / 'c.pkl')
    assert path.exists()

    back = persistence.load(Cache, path)
    assert persistence.validate(cache, back)
    assert np.array_equal(back.data, cache.data)


def test_load_wrong_type_raises(cache, tmp_path):
    path = persistence.save(cache, tmp_path / 'c.pkl')

    @persistence.cache_class
    class Other:
        x: int = 0

    with pytest.raises(TypeError, match='expected Other'):
        persistence.load(Other, path)


def test_as_dict(cache):
    assert set(persistence.as_dict(cache)) == {'exp_date', 'name', 'alpha', 'data', 'note'}
    assert persistence.as_dict(cache)['alpha'] == 1.0


def test_cache_fields_yields_specs(cache):
    specs = {f.name: spec for f, spec in persistence.cache_fields(cache)}
    assert specs['exp_date'].filename is True
    assert specs['alpha'].validator is True
    assert specs['note'].filename is False


def test_repr_shows_identifying_fields_only(cache):
    assert repr(cache) == "Cache(exp_date='20260101', name='run0', alpha=1.0)"


def test_defaults_apply():
    c = Cache(exp_date='d', name='n', alpha=0.0)
    assert c.data is None
    assert c.note == ''


def test_non_cache_class_raises():
    with pytest.raises(TypeError, match='not a cache class'):
        list(persistence.cache_fields(object()))
