import logging

import pytest

from shoplift.models import quantize_from


def test_quantize_defaults_by_device():
    assert quantize_from({}) == 16                       # GPU 0 by default
    assert quantize_from({"device": 0}) == 16
    assert quantize_from({"device": "cpu"}) == 32


def test_quantize_explicit():
    assert quantize_from({"quantize": 32}) == 32
    assert quantize_from({"quantize": "fp16", "device": "cpu"}) == 16
    assert quantize_from({"quantize": 16, "half": False}) == 16   # quantize wins over the old key
    with pytest.raises(ValueError):
        quantize_from({"quantize": 8})                   # INT8 needs a calibrated export, not a flag


def test_old_half_key_still_works(caplog):
    with caplog.at_level(logging.WARNING):
        assert quantize_from({"half": True}) == 16
        assert quantize_from({"half": False}) == 32
    assert "deprecated" in caplog.text
