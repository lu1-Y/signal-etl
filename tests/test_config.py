"""Configuration parsing, validation and serialisation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from signal_etl.config import (
    CleaningConfig,
    FilterSpec,
    PipelineConfig,
    default_filter_chain,
    load_config,
)
from signal_etl.errors import ConfigError


def test_default_chain_orders_impulse_narrowband_broadband_then_polish():
    names = [spec.name for spec in default_filter_chain()]
    assert names == ["median", "notch", "butter_lowpass", "savgol"]


def test_default_config_round_trips_through_json():
    config = PipelineConfig()
    payload = json.loads(config.to_json())
    assert payload["filters"][0]["name"] == "median"
    assert PipelineConfig.from_mapping(payload) == config


def test_from_mapping_rejects_unknown_top_level_keys():
    with pytest.raises(ConfigError, match="unknown config key"):
        PipelineConfig.from_mapping({"nope": 1})


def test_from_mapping_rejects_unknown_cleaning_keys():
    with pytest.raises(ConfigError, match="unknown CleaningConfig key"):
        PipelineConfig.from_mapping({"cleaning": {"missing_strategyy": "zero"}})


def test_from_mapping_requires_a_mapping():
    with pytest.raises(ConfigError, match="must be a mapping"):
        PipelineConfig.from_mapping([1, 2, 3])


def test_cleaning_config_validates_enums_and_ranges():
    with pytest.raises(ConfigError, match="missing_strategy"):
        CleaningConfig(missing_strategy="magic")
    with pytest.raises(ConfigError, match="max_gap_samples"):
        CleaningConfig(max_gap_samples=0)
    with pytest.raises(ConfigError, match="detrend"):
        CleaningConfig(detrend="quadratic")


def test_pipeline_config_requires_at_least_one_filter():
    with pytest.raises(ConfigError, match="at least one filter"):
        PipelineConfig(filters=())


def test_pipeline_config_rejects_zero_jobs():
    with pytest.raises(ConfigError, match="jobs must be >= 1"):
        PipelineConfig(jobs=0)


def test_filter_spec_accepts_string_mapping_and_spec():
    spec = FilterSpec.from_any("median")
    assert spec.name == "median" and spec.params == {}
    from_mapping = FilterSpec.from_any({"name": "notch", "freq": 60.0})
    assert from_mapping.params == {"freq": 60.0}
    assert FilterSpec.from_any(from_mapping) is from_mapping
    with pytest.raises(ConfigError, match="missing 'name'"):
        FilterSpec.from_any({"freq": 50.0})
    with pytest.raises(ConfigError, match="unsupported filter spec"):
        FilterSpec.from_any(42)


def test_filter_spec_rejects_empty_name_and_bad_params():
    with pytest.raises(ConfigError, match="non-empty string"):
        FilterSpec(name="   ")
    with pytest.raises(ConfigError, match="must be a mapping"):
        FilterSpec(name="median", params=[("window", 5)])


def test_load_config_reads_json_file(tmp_path: Path):
    json_path = tmp_path / "job.json"
    json_path.write_text(
        json.dumps({"jobs": 3, "filters": [{"name": "median", "window": 9}]}), encoding="utf-8"
    )
    config = load_config(json_path)
    assert config.jobs == 3
    assert config.filters[0].params == {"window": 9}


def test_load_config_reads_toml_file(tmp_path: Path):
    pytest.importorskip("tomllib", reason="tomllib needs Python >= 3.11")
    toml_path = tmp_path / "job.toml"
    toml_path.write_text('[cleaning]\nmissing_strategy = "zero"\n', encoding="utf-8")
    assert load_config(toml_path).cleaning.missing_strategy == "zero"


def test_load_config_treats_empty_yaml_as_default(tmp_path: Path):
    pytest.importorskip("yaml")
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    assert load_config(path) == PipelineConfig()


def test_load_config_without_source_returns_default():
    assert load_config(None) == PipelineConfig()


def test_load_config_rejects_unknown_suffix_and_missing_file(tmp_path: Path):
    path = tmp_path / "job.ini"
    path.write_text("[x]\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="unsupported config format"):
        load_config(path)
    with pytest.raises(ConfigError, match="config file not found"):
        load_config(tmp_path / "absent.json")
