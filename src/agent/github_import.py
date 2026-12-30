"""GitHub 导入：仓库链接 / 文件链接 -> 文本 -> 拆知识点存档。

仓库：抓基本信息（描述/star/语言）+ README + 文件树，拼成一份
Markdown 后走普通文档导入，卡片进文档库、挂当前存档。
文件：抓 raw 内容直接导入。只用标准库 urllib，无需 token
（公开仓库；API 有匿名限额，超限会明确报错）。
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

from .ingest import IngestError, import_document
from .store import MemoryStore

_URL = re.compile(
    r"github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?"
    r"(?:/(?:blob|tree)/([^/]+)/(.+?))?(?:[?#].*)?$"
)


class GithubError(IngestError):
    pass


def _get(url: str, accept: str = "application/vnd.github+json") -> bytes:
    # 网络抖动（SSL 中断等）重试 3 次；HTTP 错误不重试
    last = None
    for attempt in range(3):
        headers = {"User-Agent": "memory-agent", "Accept": accept}
        token = os.environ.get("GITHUB_TOKEN", "")
        if token and "github" in url:
            # 登录态：API 限额 60 -> 5000 次/小时，还能抓私有仓库
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise GithubError(
                    "GitHub 上找不到这个仓库/文件（私有仓库需要 token，暂不支持）")
            if e.code in (403, 429):
                raise GithubError("GitHub API 匿名限额用完了")
            raise GithubError(f"GitHub 请求失败 HTTP {e.code}")
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = e
    raise GithubError(f"连不上 GitHub（重试 3 次仍失败）：{last}")


def parse_github_url(url: str) -> tuple[str, str, str | None, str | None]:
    m = _URL.search(url.strip())
    if not m:
        raise GithubError("不是 GitHub 链接，格式如 https://github.com/owner/repo")
    owner, repo, ref, path = m.groups()
    return owner, repo, ref, path


def fetch_github_text(url: str) -> tuple[str, str]:
    """返回 (存档文件名, 文本)。"""
    owner, repo, ref, path = parse_github_url(url)
    if path:  # 单个文件
        raw_url = (f"https://raw.githubusercontent.com/{owner}/{repo}/"
                   f"{ref}/{path}")
        raw, last_err = None, None
        for url in (raw_url,
                    f"https://cdn.jsdelivr.net/gh/{owner}/{repo}"
                    f"@{ref}/{path}",
                    f"https://ghfast.top/{raw_url}"):
            try:
                raw = _get(url, accept="text/plain")
                break
            except GithubError as e:
                last_err = e
        if raw is None:
            raise last_err
        name = path.rsplit("/", 1)[-1]
        if "." not in name:
            name += ".md"
        return f"github-{owner}-{repo}-{name}", raw.decode("utf-8", "replace")

    # 先走 raw 直链抓 README（不限额），API 只做可选补充：
    # 匿名 API 每小时 60 次/出口 IP，校园网等共享出口很容易被用完。
    readme, branch = None, "main"
    for cand in ("main", "master", "develop"):
        for name in ("README.md", "readme.md", "README.rst", "README.txt"):
            raw = (f"https://raw.githubusercontent.com/{owner}/{repo}/"
                   f"{cand}/{name}")
            # 直连被掐（SSL 中断）时依次走镜像通道
            for url in (raw,
                        f"https://cdn.jsdelivr.net/gh/{owner}/{repo}"
                        f"@{cand}/{name}",
                        f"https://ghfast.top/{raw}"):
                try:
                    text = _get(url, accept="text/plain").decode(
                        "utf-8", "replace")
                    # 镜像可能返回空内容/错误页，太短视为失败换通道
                    if len(text.strip()) < 200:
                        continue
                    readme = text
                    branch = cand
                    break
                except GithubError:
                    continue
            if readme:
                break
        if readme:
            break
    if readme is None:
        raise GithubError(
            "抓不到 README：仓库不存在、私有，或网络连不上 GitHub")

    info_line = f"主页：https://github.com/{owner}/{repo}"
    tree_lines = []
    try:
        info = json.loads(_get(f"https://api.github.com/repos/{owner}/{repo}"))
        branch = info.get("default_branch", branch)
        info_line = (
            f"{info.get('description') or ''}\n\n"
            f"语言：{info.get('language')}，Star：{info.get('stargazers_count')}，"
            f"Fork：{info.get('forks_count')}，默认分支：{branch}，"
            f"主页：{info.get('html_url')}")
        tree = json.loads(_get(
            f"https://api.github.com/repos/{owner}/{repo}/git/trees/"
            f"{branch}?recursive=1"))
        tree_lines = [t["path"] for t in tree.get("tree", [])
                      if t.get("type") == "blob"][:300]
    except GithubError:
        pass  # API 限额/失败不影响 README 存档

    text = (
        f"# {owner}/{repo}\n{info_line}\n\n"
        f"# README\n{readme}\n\n"
        + (f"# 文件结构（共 {len(tree_lines)} 个文件）\n"
           + "\n".join(tree_lines) if tree_lines else "")
    )
    return f"github-{owner}-{repo}.md", text


def import_github(store: MemoryStore, url: str,
                  archive_id: int | None = None) -> dict:
    filename, text = fetch_github_text(url)
    report = import_document(store, filename, text.encode("utf-8"),
                             archive_id=archive_id)
    report["url"] = url
    report["excerpt"] = text[:3000]
    return report
