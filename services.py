"""Real MCP + AgentArts integrations. No mock predictions or embedded credentials."""
from __future__ import annotations

import base64
import io
import json
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, quote

import requests
from PIL import Image, ImageOps

MCP_URL = os.environ.get(
    "ANOMALYDINO_MCP_URL",
    "https://maxianglin-anomalydino-mcp.hf.space/gradio_api/mcp/",
)
AGENTARTS_API_URL = os.environ.get(
    "AGENTARTS_API_URL",
    "https://defaultgw-ha2tmmrymq.cn-southwest-2.huaweicloud-agentarts.com/"
    "runtimes/agent-arts-8043821b08934cc9a0e7c84b1439395d/invocations",
)


class IntegrationError(RuntimeError):
    """A user-safe failure to contact or parse an actual upstream service."""


def _json_or_text(text: str) -> Any:
    text = text.strip()
    if text.startswith('```'):
        text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.I).strip()
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return text


def _parse_sse(raw: str) -> list[Any]:
    """Parse Server-Sent Events and retain *only* actual data payloads."""
    records: list[Any] = []
    data_lines: list[str] = []
    for line in (raw.replace('\r\n', '\n') + '\n\n').split('\n'):
        if line.startswith('data:'):
            data_lines.append(line[5:].lstrip(' '))
        elif not line.strip():
            if data_lines:
                joined = '\n'.join(data_lines)
                if joined != '[DONE]':
                    records.append(_json_or_text(joined))
                data_lines.clear()
    return records


def _http_payload(response: requests.Response) -> list[Any]:
    """Decode MCP and AgentArts JSON/SSE bodies as UTF-8, not HTTP's Latin-1 fallback.

    ``requests.Response.text`` may decode ``text/event-stream`` without an
    explicit charset as ISO-8859-1.  That silently turns Chinese fields such
    as ``location_summary`` into mojibake, which then contaminates AgentArts
    evidence and its final Chinese report. SSE and JSON use UTF-8.
    """
    ct = response.headers.get('content-type', '').lower()
    raw = response.content
    if isinstance(raw, bytes):
        try:
            body = raw.decode('utf-8-sig')
        except UnicodeDecodeError as exc:
            raise IntegrationError('外部服务返回的 JSON/SSE 不是有效 UTF-8，无法可靠解析中文内容。') from exc
    else:
        # Compatibility with test doubles that expose ``text`` but not bytes.
        body = response.text
    if 'text/event-stream' in ct or body.lstrip().startswith(('event:', 'data:')):
        return _parse_sse(body)
    obj = _json_or_text(body)
    return obj if isinstance(obj, list) else [obj]


def _safe_err(response: requests.Response) -> str:
    # Do not dump potential upstream auth headers, full response payloads, or image data.
    try:
        j = response.json()
        msg = str(j.get('message') or j.get('error') or j.get('detail') or '')
        return msg[:280]
    except (ValueError, AttributeError):
        return response.text[:180].replace('\n', ' ')


class MCPClient:
    """Minimal standards-based Streamable HTTP MCP client for Gradio MCP.

    Uses initialize -> initialized notification -> tools/list or tools/call on one
    HTTP session, preserving the MCP-Session-Id header when the server issues it.
    Supports either JSON or SSE responses.
    """

    def __init__(self, url: str = MCP_URL, session: requests.Session | None = None):
        parsed = urlparse(url)
        if parsed.scheme != 'https' or not parsed.hostname or not parsed.path.endswith('/mcp/'):
            raise IntegrationError('MCP URL 必须是 HTTPS 的 /gradio_api/mcp/ 地址。')
        self.url = url
        self.http = session if session is not None else requests.Session()
        self.seq = 0
        self.session_id = None
        self.version = '2025-03-26'
        self.initialized = False

    def _send(self, payload: dict) -> list[Any]:
        headers = {
            'Content-Type': 'application/json',
            'Accept': 'application/json, text/event-stream',
            'MCP-Protocol-Version': self.version,
        }
        if self.session_id:
            headers['Mcp-Session-Id'] = self.session_id
        try:
            resp = self.http.post(self.url, json=payload, headers=headers, timeout=(15, 180))
        except requests.RequestException as exc:
            raise IntegrationError(f'MCP 网络请求失败：{type(exc).__name__}') from exc
        if resp.status_code >= 400:
            raise IntegrationError(f'MCP HTTP {resp.status_code}：{_safe_err(resp)}')
        self.session_id = resp.headers.get('Mcp-Session-Id', self.session_id)
        return _http_payload(resp)

    def _rpc(self, method: str, params: dict | None = None) -> Any:
        self.seq += 1
        payload = {'jsonrpc': '2.0', 'id': self.seq, 'method': method}
        if params is not None:
            payload['params'] = params
        events = self._send(payload)
        for event in events:
            if isinstance(event, dict) and event.get('id') == self.seq:
                if event.get('error'):
                    raise IntegrationError(f'MCP {method} 返回错误：{str(event["error"])[:350]}')
                return event.get('result')
        # A broken proxy may strip JSON-RPC framing; do not pretend that call succeeded.
        raise IntegrationError(f'MCP {method} 没有返回匹配的 JSON-RPC 响应。')

    def initialize(self):
        if self.initialized:
            return
        result = self._rpc('initialize', {
            'protocolVersion': self.version,
            'capabilities': {},
            'clientInfo': {'name': 'industrial-evidence-agent-space', 'version': '1.0.0'},
        })
        if isinstance(result, dict) and result.get('protocolVersion'):
            self.version = str(result['protocolVersion'])
        self._send({'jsonrpc': '2.0', 'method': 'notifications/initialized'})
        self.initialized = True

    def call(self, name: str, arguments: dict) -> Any:
        self.initialize()
        result = self._rpc('tools/call', {'name': name, 'arguments': arguments})
        if isinstance(result, dict) and result.get('isError'):
            raise IntegrationError(f'MCP 工具 {name} 执行失败：{str(result.get("content"))[:380]}')
        return result

    def list_tools(self) -> list[dict]:
        self.initialize()
        result = self._rpc('tools/list', {})
        return result.get('tools', []) if isinstance(result, dict) else []


def _unpack_mcp_result(result: Any) -> Any:
    """Gradio MCP tools return {content:[{type:'text',text:'{...}'}]}."""
    if isinstance(result, str):
        return _json_or_text(result)
    if isinstance(result, dict):
        if result.get('isError'):
            raise IntegrationError(f'MCP 返回错误：{str(result.get("content"))[:280]}')
        if 'content' in result and isinstance(result['content'], list):
            for item in result['content']:
                if isinstance(item, dict) and isinstance(item.get('text'), str):
                    parsed = _json_or_text(item['text'])
                    # Gradio may encode tool responses as quoted JSON strings.
                    if isinstance(parsed, str) and parsed.strip().startswith(('{', '[')):
                        parsed = _json_or_text(parsed)
                    return parsed
        return result
    return result


def _select_tool(tools: list[dict], suffix: str, preferred: str) -> str:
    names = [t.get('name', '') for t in tools if isinstance(t, dict)]
    if preferred in names:
        return preferred
    candidates = [n for n in names if n.lower().endswith(suffix)]
    if len(candidates) == 1:
        return candidates[0]
    raise IntegrationError(f'未找到 MCP {suffix} 工具；已发现：{", ".join(names[:10])}')


def list_categories(client: MCPClient | None = None) -> tuple[list[str], dict]:
    c = client or MCPClient()
    name = _select_tool(c.list_tools(), 'list_categories', 'anomalydino_mcp_list_categories')
    data = _unpack_mcp_result(c.call(name, {}))
    names: list[str] = []
    def add(item):
        if isinstance(item, str):
            if item.strip(): names.append(item.strip())
        elif isinstance(item, dict):
            v = item.get('category') or item.get('name') or item.get('id')
            if isinstance(v, str) and v.strip(): names.append(v.strip())
    if isinstance(data, list):
        for item in data: add(item)
    elif isinstance(data, dict):
        for key in ('categories', 'supported_categories', 'available_categories', 'class_names', 'list'):
            value = data.get(key)
            if isinstance(value, list):
                for item in value: add(item)
                break
            if isinstance(value, dict):
                for k in value: add(k)
                break
    elif isinstance(data, str):
        for name in re.split(r'[,，\n]', data):
            add(name)
    return sorted(set(names)), {'raw': data, 'count': len(set(names))}


def image_to_data_uri(filepath: str) -> str:
    """Serialize Gradio file to the image representation documented by the MCP tool."""
    path = Path(filepath)
    if not path.is_file():
        raise IntegrationError('请先上传图片。')
    if path.stat().st_size > 30 * 1024 * 1024:
        raise IntegrationError('图片文件超过 30 MB，请压缩后重试。')
    try:
        with Image.open(path) as original:
            if original.width * original.height > 25_000_000:
                raise IntegrationError('图片分辨率超过 2500 万像素，请缩小后重试。')
            img = ImageOps.exif_transpose(original)
            img = img.convert('RGB')
            img.thumbnail((2560, 2560), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            img.save(out, format='JPEG', quality=93, optimize=True)
            data = out.getvalue()
    except IntegrationError:
        raise
    except Exception as exc:
        raise IntegrationError('无法读取图片，请上传有效的 JPG/PNG/WebP 文件。') from exc
    return 'data:image/jpeg;base64,' + base64.b64encode(data).decode('ascii')


def upload_image_to_mcp(filepath: str, *, session: requests.Session | None = None,
                        mcp_url: str = MCP_URL) -> str:
    """Upload to the *same* remote Gradio Space and return its HTTPS file URL.

    Gradio's MCP image-file schema describes a publicly retrievable URL. This is
    more compatible than passing a local path or assuming data URIs are accepted.
    """
    p = Path(filepath)
    if not p.is_file():
        raise IntegrationError('图片文件不存在。')
    if p.stat().st_size > 30 * 1024 * 1024:
        raise IntegrationError('图片超过 30 MB，请压缩后重试。')
    parsed = urlparse(mcp_url)
    if parsed.scheme != 'https' or not parsed.hostname or not parsed.path.endswith('/gradio_api/mcp/'):
        raise IntegrationError('MCP 服务地址不是有效的 Gradio HTTPS 端点。')
    upload_url = f'{parsed.scheme}://{parsed.netloc}/gradio_api/upload'
    mime = 'image/png' if p.suffix.lower() == '.png' else 'image/webp' if p.suffix.lower() == '.webp' else 'image/jpeg'
    try:
        with open(p, 'rb') as fh:
            r = (session or requests).post(upload_url, files={'files': (p.name, fh, mime)}, timeout=(15, 90))
    except requests.RequestException as exc:
        raise IntegrationError(f'Gradio 图片上传失败：{type(exc).__name__}') from exc
    if r.status_code >= 400:
        raise IntegrationError(f'Gradio 上传端点 HTTP {r.status_code}：{_safe_err(r)}')
    try:
        paths = r.json()
    except ValueError as exc:
        raise IntegrationError('Gradio 上传端点没有返回文件路径 JSON。') from exc
    if not isinstance(paths, list) or not paths or not isinstance(paths[0], str):
        raise IntegrationError('Gradio 上传接口返回了不可识别的文件路径。')
    remote_path = paths[0]
    if remote_path.startswith('http'):
        rhost = urlparse(remote_path)
        if rhost.scheme == 'https' and rhost.hostname == parsed.hostname:
            return remote_path
        raise IntegrationError('上传端点返回的 URL 不属于原 MCP Space。')
    if not remote_path.startswith('/'):
        raise IntegrationError('Gradio 文件路径非法。')
    return f'{parsed.scheme}://{parsed.netloc}/gradio_api/file={quote(remote_path, safe="/")}'


def inspect_image(filepath: str, category: str = '', case_id: str = '', client: MCPClient | None = None) -> dict:
    c = client or MCPClient()
    tool = _select_tool(c.list_tools(), '_inspect', 'anomalydino_mcp_inspect')
    args = {'category': category.strip(), 'case_id': case_id.strip()}
    # Prefer remote Gradio upload to respect the MCP tool's 'HTTP file URL' schema.
    # Fall back to a data URI only if the upload endpoint is unavailable.
    upload_error = None
    try:
        args['image'] = upload_image_to_mcp(filepath, mcp_url=c.url)
    except IntegrationError as exc:
        upload_error = str(exc)
        args['image'] = image_to_data_uri(filepath)
    try:
        data = _unpack_mcp_result(c.call(tool, args))
    except IntegrationError as exc:
        if upload_error is None:
            # Some MCP wrappers accept a data URI rather than a hosted URL.
            args['image'] = image_to_data_uri(filepath)
            try:
                data = _unpack_mcp_result(c.call(tool, args))
            except IntegrationError as second_exc:
                raise IntegrationError(f'图片 URL 与 data URI 两种方式均调用失败：{exc}；{second_exc}') from second_exc
        else:
            raise IntegrationError(f'Gradio 上传失败（{upload_error}），data URI 备选方式也失败：{exc}') from exc
    if not isinstance(data, dict):
        raise IntegrationError(f'检测工具未返回 JSON 对象，实际类型：{type(data).__name__}')
    # Preserve actual values; do not invent a "normal" label when service fails.
    if 'success' not in data or ('anomaly_score' not in data and not data.get('out_of_domain')):
        raise IntegrationError('检测返回的 JSON 缺少 success 或 anomaly_score 字段，请检查 MCP 服务版本。')
    return data


def _candidate_records(value: Any, depth: int = 0) -> list[dict]:
    """Walk both node results and Huawei's final workflow output envelope."""
    if depth > 9:
        return []
    output: list[dict] = []
    if isinstance(value, dict):
        output.append(value)
        for key in (
            'outputs', 'output', 'result', 'data', 'response', 'answer',
            'body', 'user_fields', 'userFields', 'responseContent',
            'response_content',
        ):
            if key in value:
                output.extend(_candidate_records(value[key], depth + 1))
    elif isinstance(value, list):
        for item in value:
            output.extend(_candidate_records(item, depth + 1))
    elif isinstance(value, str) and value.strip().startswith(('{', '[')):
        parsed = _json_or_text(value)
        if not isinstance(parsed, str):
            output.extend(_candidate_records(parsed, depth + 1))
    return output


def _response_content_text(value: Any, depth: int = 0) -> str:
    """Extract user-facing text from responseContent, including list/dict variants."""
    if depth > 6 or value is None:
        return ''
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith(('{', '[')):
            parsed = _json_or_text(stripped)
            if not isinstance(parsed, str):
                extracted = _response_content_text(parsed, depth + 1)
                if extracted:
                    return extracted
        return stripped
    if isinstance(value, list):
        parts = [_response_content_text(item, depth + 1) for item in value]
        return '\n'.join(part for part in parts if part)
    if isinstance(value, dict):
        for key in ('verdict_text', 'responseContent', 'response_content',
                    'text', 'content', 'summary', 'answer', 'message'):
            if key in value:
                extracted = _response_content_text(value[key], depth + 1)
                if extracted:
                    return extracted
    return ''


def _workflow_event_error(events: list[Any]) -> str:
    """An HTTP 200 response may contain an SSE workflow error event."""
    for entry in events:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get('event') or '')
        data = entry.get('data')
        if not isinstance(data, dict):
            data = {}
        if name in ('error', 'exception'):
            reason = (data.get('error_reason') or data.get('error_message')
                      or data.get('error_msg') or data.get('message')
                      or entry.get('message') or '工作流执行异常')
            node_name = str(data.get('node_name') or data.get('node_id') or '')
            code = str(data.get('error_code') or data.get('code') or '')
            return 'AgentArts 工作流报错' + (f'（{node_name}）' if node_name else '') + ': ' + str(reason)[:240] + (f' [{code}]' if code else '')
        if name == 'workflow_finished':
            status = data.get('status') or {}
            if isinstance(status, dict):
                desc = str(status.get('desc') or '').lower()
                code = status.get('code')
                failed = desc in ('failed', 'error', 'failure') or code == 2
                waiting = desc in ('waiting', 'blocked')
                if failed or waiting:
                    reason = (data.get('error_message') or data.get('error_msg')
                              or data.get('error_reason') or desc or 'unknown')
                    label = '执行暂停、等待输入' if waiting else '执行失败'
                    return f'AgentArts 工作流{label}：{str(reason)[:240]}'
    return ''


def normalize_agentarts_response(response_content: Any) -> dict:
    """Extract *real* Huawei AgentArts response fields from JSON or SSE.

    Huawei's workflow_finished event places the final answer at:
        data.outputs.responseContent
    and custom End-node fields at:
        data.outputs.user_fields
    Do not confuse an HTTP 200 with successful workflow execution.
    """
    if isinstance(response_content, str):
        events = (_parse_sse(response_content)
                  if response_content.lstrip().startswith(('data:', 'event:'))
                  else [_json_or_text(response_content)])
    elif isinstance(response_content, list):
        events = response_content
    else:
        events = [response_content]

    problem = _workflow_event_error(events)
    if problem:
        raise IntegrationError(problem)

    candidates = _candidate_records(events)
    structured: dict[str, Any] = {}
    # User-supplied fields may come from End-node outputs or from
    # workflow_finished.data.outputs.user_fields; later records win.
    for rec in candidates:
        if any(k in rec for k in (
            'verdict_text', 'evidence_bundle', 'verdict', 'confidence', 'reasons'
        )):
            structured.update({
                k: rec[k]
                for k in ('verdict_text', 'evidence_bundle', 'verdict',
                          'confidence', 'reasons', 'heatmap_url', 'mask_url')
                if k in rec and rec[k] is not None
            })

    finished_reports: list[str] = []
    for event in events:
        if not isinstance(event, dict) or event.get('event') != 'workflow_finished':
            continue
        data = event.get('data') or {}
        outputs = data.get('outputs') if isinstance(data, dict) else {}
        if isinstance(outputs, dict):
            txt = _response_content_text(
                outputs.get('responseContent') or outputs.get('response_content')
            )
            if txt:
                finished_reports.append(txt)

    # Non-streaming output is also possible.
    if not finished_reports and isinstance(response_content, dict):
        txt = _response_content_text(
            response_content.get('responseContent') or response_content.get('response_content')
        )
        if txt:
            finished_reports.append(txt)

    messages: list[tuple[str, str, bool]] = []
    for event in events:
        if not isinstance(event, dict) or event.get('event') not in ('message', None):
            continue
        data = event.get('data', event)
        if not isinstance(data, dict):
            continue
        # A completed message's summary is more reliable than an individual chunk.
        text = data.get('summary') if data.get('is_finished') else None
        if not text:
            text = data.get('text') or data.get('response_content') or data.get('responseContent')
        if isinstance(text, str) and text.strip():
            messages.append((text.strip(), str(data.get('node_name') or ''),
                             bool(data.get('is_finished'))))

    report = _response_content_text(structured.get('verdict_text'))
    if not report and finished_reports:
        report = finished_reports[-1]
    if not report:
        preferred = [t for t, name, _ in messages
                     if ('最终裁定' in name or '仲裁结果' in name
                         or '检测可信度裁定' in t or '【域外告警】' in t)]
        if not preferred:
            preferred = [t for t, _, _ in messages
                         if '结论' in t or '【检测正常】' in t]
        report = preferred[-1] if preferred else ''

    verdict = str(structured.get('verdict') or '').strip()
    if verdict not in ('confirm_alarm', 'false_positive', 'downgrade_watch'):
        verdict = ''
        match = re.search(
            r'(?<![a-z_])(confirm_alarm|false_positive|downgrade_watch)(?![a-z_])',
            report,
        )
        if match:
            verdict = match.group(1)
        elif '确认报警' in report:
            verdict = 'confirm_alarm'
        elif '判定误报' in report:
            verdict = 'false_positive'
        elif '降级观察' in report:
            verdict = 'downgrade_watch'

    confidence = structured.get('confidence')
    try:
        confidence = float(confidence) if confidence not in (None, '') else None
        if confidence is not None and not 0 <= confidence <= 1:
            confidence = None
    except (TypeError, ValueError):
        confidence = None
    evidence = structured.get('evidence_bundle')
    if isinstance(evidence, str):
        evidence = _json_or_text(evidence)

    return {
        'report': report,
        'verdict': verdict,
        'confidence': confidence,
        'reasons': str(structured.get('reasons') or ''),
        'evidence_bundle': evidence if isinstance(evidence, dict) else None,
        'message_count': len(messages),
        'complete': bool(report),
    }


def call_agentarts(detection: dict, defect_desc: str = '', case_id: str = '', *,
                   url: str | None = None, api_key: str | None = None,
                   session: requests.Session | None = None) -> dict:
    api_url = url or AGENTARTS_API_URL
    key = (api_key if api_key is not None else os.getenv('AGENTARTS_API_KEY', '')).strip()
    if not key:
        raise IntegrationError('尚未配置 AGENTARTS_API_KEY，已保留检测结果，但不能执行真实仲裁。')
    parsed = urlparse(api_url)
    if parsed.scheme != 'https' or not parsed.path.endswith('/invocations'):
        raise IntegrationError('AgentArts URL 必须是 HTTPS /runtimes/.../invocations 地址。')
    if not isinstance(detection, dict):
        raise IntegrationError('检测记录格式错误。')
    iq = detection.get('image_quality') or {}
    if not isinstance(iq, dict): iq = {}
    ss = detection.get('spatial_stats') or {}
    if not isinstance(ss, dict): ss = {}
    # Actual exported arbitration Start-node includes case_id as REQUIRED.
    case_id = valid_case_id(case_id)
    condition = {
        'light': str(iq.get('light_hint') or 'stable'),
        'exposure': str(iq.get('exposure_hint') or 'normal'),
    }
    inputs = {
        'query': '请根据检测记录进行工业异常取证、反证与报警仲裁，并输出完整中文裁定报告。',
        'detection_record': json.dumps(detection, ensure_ascii=False),
        'condition': condition,
        'shape_type': str(ss.get('shape_type') or ''),
        'case_id': case_id,
        'defect_desc': defect_desc.strip(),
    }
    headers = {
        'Content-Type': 'application/json',
        'Accept': 'application/json, text/event-stream',
        'Authorization': f'Bearer {key.removeprefix("Bearer ")}',
        'x-hw-agentarts-session-id': uuid.uuid4().hex,
        'X-Invoke-Mode': 'published',
    }
    http = session or requests.Session()
    try:
        response = http.post(api_url, headers=headers, json={'inputs': inputs}, timeout=(15, 180))
    except requests.RequestException as exc:
        raise IntegrationError(f'AgentArts API 网络请求失败：{type(exc).__name__}') from exc
    if response.status_code >= 400:
        raise IntegrationError(f'AgentArts HTTP {response.status_code}：{_safe_err(response)}')
    result = normalize_agentarts_response(_http_payload(response))
    if not result['complete']:
        raise IntegrationError('AgentArts 返回 HTTP 200，但未找到裁定报告。可能是工作流结束节点未输出 responseContent；请在 AgentArts 运行时调用链中核查结束节点和消息节点。')
    return result


def valid_case_id(case_id: str) -> str:
    case_id = (case_id or '').strip()
    if not case_id:
        return 'CASE-' + uuid.uuid4().hex[:12].upper()
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', case_id):
        raise IntegrationError('案件号只允许英文字母、数字、下划线和连字符（最多64位）。')
    return case_id


def fetch_remote_image(url: str, *, session: requests.Session | None = None) -> Image.Image | None:
    """Fetch only image URLs from the known MCP Space; block arbitrary SSRF URLs."""
    if not url:
        return None
    parsed = urlparse(url)
    allowed_host = urlparse(MCP_URL).hostname
    if parsed.scheme != 'https' or parsed.hostname != allowed_host or parsed.port not in (None, 443):
        return None
    try:
        resp = (session or requests).get(url, timeout=(10, 35), stream=True, allow_redirects=False)
        if resp.status_code != 200 or not resp.headers.get('content-type', '').lower().startswith('image/'):
            return None
        content = bytearray()
        for chunk in resp.iter_content(64 * 1024):
            content.extend(chunk)
            if len(content) > 12 * 1024 * 1024:
                return None
        with Image.open(io.BytesIO(content)) as im:
            return im.convert('RGB').copy()
    except (requests.RequestException, OSError, ValueError):
        return None


def inspect_summary(rec: dict) -> dict:
    score = rec.get('anomaly_score')
    try: score = float(score) if score is not None else None
    except (ValueError, TypeError): score = None
    return {
        'category': str(rec.get('category') or '未识别'),
        'score': score,
        'is_anomaly': rec.get('is_anomaly'),
        'threshold': rec.get('threshold'),
        'success': bool(rec.get('success')),
        'out_of_domain': bool(rec.get('out_of_domain')),
        'reason': str(rec.get('reason') or ''),
    }
