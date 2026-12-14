"""Bounded tabular ingestion and descriptive quality diagnostics."""

import csv
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd


def preprocessing_config(value=None):
    """Validate declarative preprocessing; no user-provided Python transformers."""
    defaults = {'numeric_imputation': 'median', 'scale_numeric': True,
                'categorical_imputation': 'most_frequent', 'categorical_fill_value': '<missing>'}
    if value is None:
        return defaults
    if not isinstance(value, dict) or set(value)-set(defaults):
        raise ValueError('Unknown preprocessing keys or non-dictionary configuration')
    result = {**defaults, **value}
    if (result['numeric_imputation'] not in ('mean', 'median', 'most_frequent')
            or result['categorical_imputation'] not in ('most_frequent', 'constant')
            or not isinstance(result['scale_numeric'], bool)
            or not isinstance(result['categorical_fill_value'], str)
            or not 1 <= len(result['categorical_fill_value']) <= 100):
        raise ValueError('Unsupported preprocessing strategy, scaling flag or fill value')
    return result


def load_dataset(path, max_bytes=8 * 1024 * 1024, max_rows=100_000, max_columns=200):
    path = Path(path)
    if path.stat().st_size > max_bytes:
        raise ValueError("Dataset exceeds byte limit")
    if path.suffix.lower() == '.csv':
        with path.open(encoding='utf-8-sig', newline='') as stream:
            header = next(csv.reader(stream), [])
        if not header or any(not name.strip() for name in header) or len(set(header)) != len(header):
            raise ValueError("CSV requires unique nonempty column names")
        frame = pd.read_csv(path, nrows=max_rows + 1)
    elif path.suffix.lower() == '.parquet':
        import pyarrow.parquet as pq
        source = pq.ParquetFile(path)
        if source.metadata.num_rows > max_rows or source.metadata.num_columns > max_columns:
            raise ValueError("Dataset exceeds dimension limits")
        if sum(source.metadata.row_group(i).total_byte_size for i in range(source.metadata.num_row_groups)) > 128*1024*1024:
            raise ValueError("Expanded Parquet data exceeds 128 MiB")
        frame = source.read().to_pandas()
    else:
        raise ValueError("Only CSV and Parquet datasets are accepted; executable model files are refused")
    if not 1 <= len(frame) <= max_rows or not 1 <= len(frame.columns) <= max_columns:
        raise ValueError("Dataset exceeds dimension limits or is empty")
    if frame.columns.duplicated().any() or np.isinf(frame.select_dtypes('number').to_numpy()).any():
        raise ValueError("Duplicate names or infinite numerical values")
    return frame


def dataset_quality(frame, target=None):
    frame = pd.DataFrame(frame)
    columns = []
    warnings = []
    for name in frame:
        series = frame[name]
        numeric = pd.api.types.is_numeric_dtype(series)
        item = {'name': str(name), 'kind': 'numerical' if numeric else 'categorical',
                'missing': int(series.isna().sum()), 'unique': int(series.nunique())}
        if numeric:
            clean = series.dropna()
            q1, q3 = clean.quantile([.25, .75]) if len(clean) else (0., 0.)
            width = q3 - q1
            item['iqr_outliers'] = int(((clean < q1 - 1.5 * width) | (clean > q3 + 1.5 * width)).sum())
        normalized_name = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', str(name)).lower().replace('-', '_').replace(' ', '_')
        identifier_name = (normalized_name in {'id', 'identifier', 'index', 'rowid', 'recordid', 'userid', 'patientid', 'customerid', 'accountid'}
                           or normalized_name.endswith('_id') or normalized_name.startswith('id_'))
        sequential = False
        if numeric and len(series) > 1 and series.notna().all() and series.nunique() == len(series):
            values = series.to_numpy(dtype=float)
            sequential = bool(np.isfinite(values).all() and np.all(values == np.floor(values))
                              and np.all(np.diff(np.sort(values)) == 1))
        if len(frame) > 1 and series.nunique() == len(frame) and (identifier_name or sequential):
            warnings.append(f'{name}: unique per row; inspect identifier leakage')
        if series.nunique() < 2:
            warnings.append(f'{name}: constant or empty')
        if target is not None and name != target:
            target_values = frame[target]
            try:
                equal = series.eq(target_values)
            except TypeError:
                equal = series.astype(object).eq(target_values.astype(object))
            if (equal.fillna(False) | (series.isna() & target_values.isna())).all():
                warnings.append(f'{name}: duplicates target; potential direct leakage')
        columns.append(item)
    result = {'rows': len(frame), 'columns': columns,
              'duplicate_rows': int(frame.duplicated().sum()), 'warnings': warnings,
              'version_sha256': hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest(),
              'limitations': ['Heuristic leakage warnings cannot detect every semantic or temporal leakage path']}
    if target is not None:
        counts = frame[target].value_counts()
        result['class_counts'] = {str(k): int(v) for k, v in counts.items()}
        minority_fraction = float(counts.min() / counts.sum()) if len(counts) else None
        result['minority_fraction'] = minority_fraction
        if minority_fraction is not None and minority_fraction < .1:
            warnings.append('Target minority fraction is below 0.1; inspect class imbalance')
    return result
