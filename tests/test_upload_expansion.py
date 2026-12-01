import io

import pandas as pd
import pytest

from modelwitness.api import parse_dataset


def test_dictionary_encoded_parquet_does_not_expand_unbounded_strings():
    pytest.importorskip('pyarrow')
    frame=pd.DataFrame({'category':['x'*8192]*100,'target':[0,1]*50})
    encoded=io.BytesIO()
    frame.to_parquet(encoded,index=False)
    assert len(encoded.getvalue())<32*1024
    with pytest.raises(ValueError,match='1024'):
        parse_dataset(encoded.getvalue(),'.parquet')
