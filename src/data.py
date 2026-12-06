import os
from pathlib import Path

import boto3
import pandas as pd
from dotenv import load_dotenv

num = ["latitude", "longitude", "accommodates", "bathrooms",
       "bedrooms", "beds", "minimum_nights"]
cat = ["neighbourhood_cleansed", "property_type", "room_type"]


def load_data():
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
    )
    obj = s3.get_object(
        Bucket=os.getenv("S3_BUCKET", "mlops26-course-bucket"),
        Key=os.getenv("S3_KEY", "prepared/train.csv"),
    )
    with obj["Body"] as f:
        df = pd.read_csv(f, dtype={"listing_id": str})
    return df
