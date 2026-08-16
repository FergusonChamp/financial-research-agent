"""RAG Bring-up 三层诊断：Docker / Qdrant / DashScope Embedding。

用法（项目根目录）:
  python scripts/diagnose_rag_bringup.py

不修改业务数据；Embedding 节会发真实小请求（需 API Key）。
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent_base.llm.providers.qwen import resolve_qwen_api_key  # noqa: E402
from langgraph_rag.runtime.config import RagRuntimeConfig  # noqa: E402


def _ok(msg: str) -> None:
    print(f"PASS: {msg}")


def _fail(msg: str) -> None:
    print(f"FAIL: {msg}")


def _info(msg: str) -> None:
    print(f"INFO: {msg}")


def _run(cmd: list[str], timeout: float = 30.0) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        return proc.returncode, out.strip()
    except FileNotFoundError:
        return 127, f"命令不存在: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return 124, "超时"


def diagnose_docker() -> bool:
    print("\n=== 1. Docker ===")
    docker = shutil.which("docker")
    if not docker:
        _fail("PATH 中找不到 docker。请安装/启动 Docker Desktop 并重开终端。")
        return False
    _ok(f"docker 可执行: {docker}")

    code, out = _run(["docker", "version", "--format", "{{.Server.Version}}"])
    if code != 0:
        _fail(f"docker version 失败 (exit={code}): {out[:300]}")
        return False
    _ok(f"Docker Engine: {out or '(ok)'}")

    code, out = _run(["docker", "compose", "version"])
    if code != 0:
        _fail(f"docker compose 不可用: {out[:300]}")
        return False
    _ok(out.splitlines()[0] if out else "docker compose ok")

    code, out = _run(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"])
    qdrant_imgs = [line for line in out.splitlines() if "qdrant" in line.lower()]
    if qdrant_imgs:
        _ok(f"本地已有 qdrant 镜像: {', '.join(qdrant_imgs[:5])}")
    else:
        _fail(
            "本地无 qdrant 镜像。若 compose pull 报 auth.docker.io EOF，"
            "请在 Docker Desktop → Settings → Docker Engine 配置 registry-mirrors 后重试 "
            "`docker compose pull qdrant`。"
        )
        return False
    return True


def diagnose_qdrant(config: RagRuntimeConfig) -> bool:
    print("\n=== 2. Qdrant HTTP ===")
    url = config.qdrant_url.rstrip("/") + "/collections"
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(url)
    except httpx.RequestError as exc:
        _fail(f"无法连接 {url}: {exc}")
        return False

    if resp.status_code == 200:
        _ok(f"Qdrant 可达 ({url}) status=200")
        return True
    if resp.status_code == 502:
        _fail(
            f"Qdrant 返回 502 ({url})。通常表示容器未真正 Running 或端口被占用；"
            "先 `docker compose ps` / `docker compose up -d qdrant`。"
        )
        return False
    _fail(f"Qdrant 异常 status={resp.status_code} body={resp.text[:200]!r}")
    return False


async def _post_embeddings(
    *,
    api_key: str,
    base_url: str,
    model: str,
    texts: list[str],
) -> tuple[int, str]:
    async with httpx.AsyncClient(
        base_url=base_url.rstrip("/"),
        timeout=60.0,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    ) as client:
        resp = await client.post(
            "/embeddings",
            json={"model": model, "input": texts},
        )
        return resp.status_code, resp.text


async def diagnose_embedding(config: RagRuntimeConfig) -> bool:
    print("\n=== 3. DashScope Embedding ===")
    api_key = resolve_qwen_api_key()
    if not api_key:
        _fail("未找到 API Key（dashscope.api_key / DASHSCOPE_API_KEY / QWEN_API_KEY）")
        return False
    _ok("API Key 已配置")
    _info(f"model={config.embedding_model} base={config.embedding_base_url}")

    status1, body1 = await _post_embeddings(
        api_key=api_key,
        base_url=config.embedding_base_url,
        model=config.embedding_model,
        texts=["ping"],
    )
    print(f"INFO: 单条请求 status={status1} body[:500]={body1[:500]!r}")
    ok_single = 200 <= status1 < 300
    if ok_single:
        _ok("单条 embedding 成功（说明密钥/模型基本可用）")
    else:
        _fail("单条 embedding 失败（先修模型名/权限/地域，再谈批大小）")

    status11, body11 = await _post_embeddings(
        api_key=api_key,
        base_url=config.embedding_base_url,
        model=config.embedding_model,
        texts=[f"t{i}" for i in range(11)],
    )
    print(f"INFO: 11 条请求 status={status11} body[:500]={body11[:500]!r}")
    if 200 <= status11 < 300:
        _info("11 条也成功（当前账号/模型批上限可能 >10）")
    else:
        _ok(
            "11 条失败符合预期（DashScope text-embedding-v3 常见批上限为 10）；"
            "请使用 `python scripts/index_chunks.py --batch-size 10`"
        )

    return ok_single


async def amain() -> int:
    config = RagRuntimeConfig.from_env()
    print("RAG Bring-up 诊断")
    print(f"qdrant_url={config.qdrant_url}")
    print(f"collection={config.qdrant_collection}")

    docker_ok = diagnose_docker()
    qdrant_ok = diagnose_qdrant(config)
    emb_ok = await diagnose_embedding(config)

    print("\n=== 汇总 ===")
    print(f"Docker:  {'PASS' if docker_ok else 'FAIL'}")
    print(f"Qdrant:  {'PASS' if qdrant_ok else 'FAIL'}")
    print(f"Embed:   {'PASS' if emb_ok else 'FAIL'}")
    if docker_ok and qdrant_ok and emb_ok:
        print("建议下一步: python scripts/index_chunks.py && python scripts/run_rag.py \"...\"")
        return 0
    print(
        "建议顺序: 先修 FAIL 项 → docker compose up -d qdrant "
        "→ index_chunks(batch≤10) → check_rag_env → run_rag"
    )
    return 1


def main() -> int:
    return asyncio.run(amain())


if __name__ == "__main__":
    raise SystemExit(main())
