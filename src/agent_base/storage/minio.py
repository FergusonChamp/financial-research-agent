"""MinIO / S3 兼容对象存储客户端。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import BinaryIO


@dataclass
class MinioSettings:
    endpoint: str = "localhost:9000"
    access_key: str = "minioadmin"
    secret_key: str = "minioadmin"
    secure: bool = False
    bucket: str = "agent-assets"


class MinioClient:
    def __init__(self, settings: MinioSettings | None = None) -> None:
        self.settings = settings or MinioSettings()
        self._client = None

    def connect(self) -> None:
        try:
            from minio import Minio
        except ImportError as exc:
            raise ImportError("请安装 agent-base[storage] 以启用 MinIO 支持") from exc
        self._client = Minio(
            self.settings.endpoint,
            access_key=self.settings.access_key,
            secret_key=self.settings.secret_key,
            secure=self.settings.secure,
        )

    def healthcheck(self) -> bool:
        if self._client is None:
            self.connect()
        assert self._client is not None
        # 列出 buckets 作为轻量连通性探测
        self._client.list_buckets()
        return True

    def ensure_bucket(self, bucket: str | None = None) -> None:
        if self._client is None:
            self.connect()
        assert self._client is not None
        name = bucket or self.settings.bucket
        if not self._client.bucket_exists(name):
            self._client.make_bucket(name)

    def put_object(
        self,
        object_name: str,
        data: BinaryIO,
        length: int,
        *,
        bucket: str | None = None,
        content_type: str = "application/octet-stream",
    ) -> str:
        if self._client is None:
            self.connect()
        assert self._client is not None
        name = bucket or self.settings.bucket
        self.ensure_bucket(name)
        self._client.put_object(name, object_name, data, length, content_type=content_type)
        return f"s3://{name}/{object_name}"
