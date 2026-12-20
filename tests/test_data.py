from io import BytesIO
from unittest.mock import Mock

import pandas as pd
import pytest
from botocore.exceptions import ClientError

from src.data import load_data, split_data


def test_read_s3(monkeypatch):
    body = BytesIO(b"listing_id,price\n001,100\n002,150\n")
    s3 = Mock()
    s3.get_object.return_value = {"Body": body}
    monkeypatch.setattr("src.data.boto3.client", lambda *a, **k: s3)
    monkeypatch.setattr("src.data.load_dotenv", lambda *a: None)
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "small.csv")

    df = load_data()
    s3.get_object.assert_called_once_with(Bucket="test-bucket", Key="small.csv")
    assert df["listing_id"].tolist() == ["001", "002"]
    assert df["price"].tolist() == [100, 150]
    assert body.closed


def test_s3_error(monkeypatch):
    s3 = Mock()
    s3.get_object.side_effect = ClientError(
        {"Error": {"Code": "NoSuchKey", "Message": "not found"}}, "GetObject"
    )
    monkeypatch.setattr("src.data.boto3.client", lambda *a, **k: s3)
    monkeypatch.setattr("src.data.load_dotenv", lambda *a: None)
    with pytest.raises(ClientError):
        load_data()


def test_months():
    df = pd.DataFrame({
        "listing_id": ["1", "1", "2", "1"],
        "snapshot_date": ["2026-09-17", "2026-03-10", "2026-06-11", "2026-06-11"],
        "price": [120, 90, 150, 100],
    })
    train, val, test = split_data(df)
    assert train.price.tolist() == [90]
    assert val.price.tolist() == [150, 100]
    assert test.price.tolist() == [120]


def test_one_month():
    df = pd.DataFrame({"snapshot_date": ["2026-03-10"]})
    with pytest.raises(ValueError, match="S3_KEY"):
        split_data(df)


def test_default_key(monkeypatch):
    s3 = Mock()
    s3.get_object.return_value = {"Body": BytesIO(b"listing_id,price\n001,100\n")}
    monkeypatch.setattr("src.data.boto3.client", lambda *a, **k: s3)
    monkeypatch.setattr("src.data.load_dotenv", lambda *a: None)
    monkeypatch.delenv("S3_KEY", raising=False)
    load_data()
    assert s3.get_object.call_args.kwargs["Key"] == "prepared/listings.csv"


def test_duplicates():
    df = pd.DataFrame({
        "listing_id": ["1"] * 4,
        "snapshot_date": ["2026-03-21", "2026-03-21", "2026-06-19", "2026-09-17"],
    })
    train, val, test = split_data(df)
    assert len(train) == len(val) == len(test) == 1
