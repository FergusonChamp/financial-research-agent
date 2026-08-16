"""巨潮资讯公告 Provider。"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import httpx

from financial_agent.evidence.schemas import Evidence
from financial_agent.providers.ashare.cache import FileCache
from financial_agent.providers.ashare.errors import (
    DisclosureEmptyError,
    ParseFailedError,
    ProviderUnavailableError,
)


class AshareDisclosureProvider:
    """查询巨潮年报/公告，尽量下载 PDF 抽取文本。"""

    USER_AGENT = (
        "Mozilla/5.0 (compatible; FinancialResearchAgent/0.1; +local-research)"
    )

    def __init__(
        self,
        cache: FileCache | None = None,
        *,
        timeout: float = 20.0,
        max_pdf_chars: int = 4000,
    ) -> None:
        self.cache = cache or FileCache()
        self.timeout = timeout
        self.max_pdf_chars = max_pdf_chars

    def list_annual_reports(
        self,
        *,
        ticker: str,
        company: str,
        start_date: str = "20210101",
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        end_date = end_date or datetime.now().strftime("%Y%m%d")
        key = f"cninfo_{ticker}_{start_date}_{end_date}"
        cached = self.cache.get_json("disclosure", key)
        if isinstance(cached, list):
            return cached
        try:
            import akshare as ak

            df = ak.stock_zh_a_disclosure_report_cninfo(
                symbol=ticker,
                market="沪深京",
                keyword="年报",
                category="年报",
                start_date=start_date,
                end_date=end_date,
            )
        except Exception as exc:  # noqa: BLE001
            raise ProviderUnavailableError(f"巨潮公告不可用: {exc}") from exc
        if df is None or df.empty:
            self.cache.set_json("disclosure", key, [])
            return []
        rows: list[dict[str, Any]] = []
        for _, r in df.iterrows():
            title = re.sub(r"</?em>", "", str(r.get("公告标题") or ""))
            if "英文" in title:
                continue
            row_code = str(r.get("代码") or ticker).zfill(6)
            if row_code != str(ticker).zfill(6):
                continue
            # 过滤子公司关联行公告（如中国平安检索中的平安银行）
            if company and ("银行" not in company) and ("银行" in title) and (
                company not in title
            ):
                continue
            rows.append(
                {
                    "ticker": row_code,
                    "company": str(r.get("简称") or company),
                    "title": title,
                    "date": str(r.get("公告时间") or ""),
                    "url": str(r.get("公告链接") or ""),
                }
            )
        self.cache.set_json("disclosure", key, rows)
        return rows

    def _download_pdf(self, url: str) -> bytes | None:
        if not url:
            return None
        cached = self.cache.get_bytes("pdf", url)
        if cached:
            return cached
        # cninfo detail page may not be direct PDF; try common PDF pattern
        candidates = [url]
        m = re.search(r"announcementId=(\d+)", url)
        stock = re.search(r"stockCode=(\d{6})", url)
        if m and stock:
            ann_id = m.group(1)
            code = stock.group(1)
            candidates.append(
                f"http://static.cninfo.com.cn/finalpage/{datetime.now().year}/"
                f"{ann_id}.PDF"
            )
            # also try extracting from detail page
            _ = code
        try:
            with httpx.Client(
                timeout=self.timeout,
                headers={"User-Agent": self.USER_AGENT},
                follow_redirects=True,
            ) as client:
                for cand in candidates:
                    try:
                        resp = client.get(cand)
                    except Exception:  # noqa: BLE001
                        continue
                    ctype = resp.headers.get("content-type", "")
                    if resp.status_code == 200 and (
                        "pdf" in ctype.lower() or resp.content[:4] == b"%PDF"
                    ):
                        self.cache.set_bytes("pdf", url, resp.content)
                        return resp.content
                    if resp.status_code == 200 and "html" in ctype.lower():
                        # try find pdf link
                        pdfs = re.findall(
                            r"https?://[^\"']+\.pdf", resp.text, flags=re.I
                        )
                        for pdf_url in pdfs[:3]:
                            try:
                                pr = client.get(pdf_url)
                            except Exception:  # noqa: BLE001
                                continue
                            if pr.status_code == 200 and (
                                pr.content[:4] == b"%PDF"
                                or "pdf" in pr.headers.get("content-type", "").lower()
                            ):
                                self.cache.set_bytes("pdf", url, pr.content)
                                return pr.content
        except Exception:  # noqa: BLE001
            return None
        return None

    def _extract_pdf_pages(self, data: bytes) -> list[tuple[int, str]]:
        """返回 (1-based page_no, text) 列表。"""
        try:
            from io import BytesIO

            from pypdf import PdfReader

            reader = PdfReader(BytesIO(data))
            pages: list[tuple[int, str]] = []
            used = 0
            max_pages = getattr(self, "max_pdf_pages", 40)
            for idx, page in enumerate(reader.pages[:max_pages], start=1):
                text = (page.extract_text() or "").strip()
                if not text:
                    continue
                # 控制总字数
                remain = self.max_pdf_chars - used
                if remain <= 0:
                    break
                clip = text[:remain]
                used += len(clip)
                pages.append((idx, clip))
            return pages
        except Exception as exc:  # noqa: BLE001
            raise ParseFailedError(f"PDF 解析失败: {exc}") from exc

    def _extract_pdf_text(self, data: bytes) -> str:
        pages = self._extract_pdf_pages(data)
        return "\n".join(t for _, t in pages)

    def to_evidence(
        self,
        *,
        ticker: str,
        company: str,
        start_date: str = "20210101",
        end_date: str | None = None,
        max_docs: int = 6,
    ) -> list[Evidence]:
        rows = self.list_annual_reports(
            ticker=ticker,
            company=company,
            start_date=start_date,
            end_date=end_date,
        )
        if not rows:
            raise DisclosureEmptyError(f"未找到巨潮年报公告: {company}({ticker})")

        fetched_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        evidence: list[Evidence] = []
        for row in rows[:max_docs]:
            title = row["title"]
            url = row["url"]
            ann_date = row["date"]
            year_m = re.search(r"(20\d{2})", title) or re.search(r"(20\d{2})", ann_date)
            year = year_m.group(1) if year_m else ann_date[:4]
            pdf = self._download_pdf(url)
            page_chunks: list[tuple[int, str]] = []
            if pdf:
                try:
                    page_chunks = self._extract_pdf_pages(pdf)
                except ParseFailedError:
                    page_chunks = []
            if page_chunks:
                # 文档级摘要 + 分页 Evidence（前若干页）
                summary = "\n".join(t for _, t in page_chunks[:3])[:1200]
                evidence.append(
                    Evidence(
                        id=f"cninfo_{ticker}_{year}_{uuid4().hex[:6]}",
                        source="cninfo.com.cn",
                        document=title,
                        page=page_chunks[0][0],
                        date=ann_date,
                        period=year,
                        content=f"{title}\n{summary}",
                        metadata={
                            "company": company,
                            "ticker": ticker,
                            "document_type": "annual_report",
                            "provider": "cninfo",
                            "url": url,
                            "fetched_at": fetched_at,
                            "page": page_chunks[0][0],
                            "page_count": len(page_chunks),
                        },
                        score=0.9,
                    )
                )
                for page_no, text in page_chunks[:8]:
                    evidence.append(
                        Evidence(
                            id=f"cninfo_{ticker}_{year}_p{page_no}_{uuid4().hex[:4]}",
                            source="cninfo.com.cn",
                            document=f"{title}#p{page_no}",
                            page=page_no,
                            date=ann_date,
                            period=year,
                            content=text,
                            metadata={
                                "company": company,
                                "ticker": ticker,
                                "document_type": "annual_report",
                                "provider": "cninfo",
                                "url": url,
                                "fetched_at": fetched_at,
                                "page": page_no,
                                "section": f"page_{page_no}",
                            },
                            score=0.85,
                        )
                    )
            else:
                content = f"{title}。来源：巨潮资讯 {url}"
                evidence.append(
                    Evidence(
                        id=f"cninfo_{ticker}_{year}_{uuid4().hex[:6]}",
                        source="cninfo.com.cn",
                        document=title,
                        date=ann_date,
                        period=year,
                        content=content,
                        metadata={
                            "company": company,
                            "ticker": ticker,
                            "document_type": "annual_report",
                            "provider": "cninfo",
                            "url": url,
                            "fetched_at": fetched_at,
                        },
                        score=0.9,
                    )
                )
        return evidence
