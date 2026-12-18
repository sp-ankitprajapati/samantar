"""Shared job storage: JSON documents in S3, status and timeline in DynamoDB."""
from __future__ import annotations

import json
import os
import time
from decimal import Decimal

import boto3

BUCKET = os.environ.get("DATA_BUCKET", "")
TABLE = os.environ.get("JOBS_TABLE", "")

_s3 = boto3.client("s3")
_ddb = boto3.resource("dynamodb")

JOB_TTL_DAYS = 30


def _key(job_id: str, name: str) -> str:
    return f"jobs/{job_id}/{name}"


def put_json(job_id: str, name: str, data) -> None:
    _s3.put_object(Bucket=BUCKET, Key=_key(job_id, name), Body=json.dumps(data).encode(),
                   ContentType="application/json")


def get_json(job_id: str, name: str):
    obj = _s3.get_object(Bucket=BUCKET, Key=_key(job_id, name))
    return json.loads(obj["Body"].read())


def exists(job_id: str, name: str) -> bool:
    try:
        _s3.head_object(Bucket=BUCKET, Key=_key(job_id, name))
        return True
    except _s3.exceptions.ClientError:
        return False


def _table():
    return _ddb.Table(TABLE)


def create_job(job_id: str, mode: str, title: str) -> None:
    now = int(time.time())
    _table().put_item(Item={
        "jobId": job_id, "status": "RUNNING", "stage": "queued", "mode": mode,
        "title": title, "createdAt": now, "updatedAt": now,
        "events": [], "expiresAt": now + JOB_TTL_DAYS * 86400,
    })


def add_event(job_id: str, stage: str, state: str, message: str, **fields) -> None:
    """Append a timeline event; extra keyword fields (such as status) are set on the job."""
    now = int(time.time())
    event = {"stage": stage, "status": state, "message": message[:300], "at": now}
    names = {"#s": "stage", "#e": "events", "#u": "updatedAt"}
    values = {":s": stage, ":e": [event], ":u": now, ":empty": []}
    expr = "SET #s = :s, #e = list_append(if_not_exists(#e, :empty), :e), #u = :u"
    for i, (k, v) in enumerate(fields.items()):
        names[f"#f{i}"] = k
        values[f":f{i}"] = Decimal(str(v)) if isinstance(v, float) else v
        expr += f", #f{i} = :f{i}"
    _table().update_item(Key={"jobId": job_id}, UpdateExpression=expr,
                         ExpressionAttributeNames=names, ExpressionAttributeValues=values)


def get_job(job_id: str) -> dict | None:
    item = _table().get_item(Key={"jobId": job_id}).get("Item")
    return _plain(item) if item else None


def _plain(value):
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    return value
