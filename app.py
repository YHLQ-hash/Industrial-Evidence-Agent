"""Industrial Evidence Agent: public-facing Gradio UI backed by real external APIs.

The image-classification button calls AnomalyDINO inspect with an empty category.
No model outputs, labels, heatmaps or arbitration results are fabricated.
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import re
from pathlib import Path

import gradio as gr
from PIL import Image, ImageOps

from services import (
    IntegrationError,
    call_agentarts,
    fetch_remote_image,
    inspect_image,
    inspect_summary,
    valid_case_id,
)

STYLE = """
.gradio-container {max-width: 1320px !important; margin: 0 auto !important;}
#hero {background:linear-gradient(118deg,#12233a,#133f4a);border-radius:18px;
       padding:25px 30px;margin:10px 0 22px;color:#fff;}
#hero h1 {color:#fff!important;margin:0 0 7px;font-size:clamp(22px,2.5vw,30px);letter-spacing:.015em;}
#hero p {color:#d0e3ea;margin:0;line-height:1.75;font-size:14px;}
#hero .eyebrow {font-size:11px;color:#94efe0;letter-spacing:.14em;margin-bottom:9px;font-weight:700;}
#main-input,#main-report {border:1px solid var(--border-color-primary);border-radius:15px;padding:16px 18px;}
#report-content {border:1px solid var(--border-color-primary);border-radius:12px;
                 padding:16px 19px;min-height:290px;}
#detect-btn {font-weight:700!important;}
#visual-evidence img {object-fit:contain!important;}
#original-preview img {max-width:100%;max-height:258px;object-fit:contain;display:block;margin:0 auto;}
#small-note {color:var(--body-text-color-subdued);font-size:12px;}
footer {display:none!important;}
"""

HEADER = """<section id=\"hero\">
  <div class=\"eyebrow\">AGENTARTS · INDUSTRIAL INTELLIGENCE</div>
  <h1>Industrial Evidence Agent · 工业异常检测与证据仲裁</h1>
  <p>AnomalyDINO 视觉检测　/　工业知识库取证　/　成像工况反证　/　三态仲裁</p>
</section>"""

VALID_VERDICT_LABELS = {
    'confirm_alarm': '确认报警',
    'false_positive': '判定误报',
    'downgrade_watch': '降级观察',
}


def _check_access(code: str) -> None:
    expected = os.environ.get('DEMO_ACCESS_CODE', '')
    if expected and (code or '') != expected:
        raise IntegrationError('访问口令不正确，未调用检测服务。')


def _fingerprint(filepath: str) -> str:
    """Track actual file bytes so a new upload never reuses another picture's result."""
    h = hashlib.sha256()
    with Path(filepath).open('rb') as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def image_preview_html(filepath: str | None) -> str:
    """Show uploaded source image without using a second Gradio file/cache URL.

    The upload component handles the original file. This independent preview is
    embedded as a small JPEG data URI, so Render/Gradio never needs to serve
    an additional temporary picture path. The bytes come only from PIL, not
    from untrusted user-provided HTML or text.
    """
    if not filepath:
        return ('<div style="font-weight:600;margin:0 0 7px;">原始图片</div>'
                '<div style="height:258px;display:flex;align-items:center;'
                'justify-content:center;color:#7a8899;background:#f4f6f8;'
                'border-radius:9px;">上传图片后显示原图</div>')
    with Image.open(filepath) as raw:
        picture = ImageOps.exif_transpose(raw).convert('RGB')
        picture.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        stream = io.BytesIO()
        picture.save(stream, format='JPEG', quality=86, optimize=True)
    encoded = base64.b64encode(stream.getvalue()).decode('ascii')
    return ('<div style="font-weight:600;margin:0 0 7px;">原始图片</div>'
            '<div id="original-preview" style="height:258px;display:flex;'
            'align-items:center;justify-content:center;overflow:hidden;'
            'background:#f4f6f8;border-radius:9px;">'
            '<img alt="原始图片" loading="eager" '
            f'src="data:image/jpeg;base64,{encoded}"></div>')


def reset_on_image_change(filepath):
    try:
        preview = image_preview_html(filepath)
        note = '图片已上传，可以识别类别或直接开始检测。' if preview else '请选择待检测图片。'
        return (preview, '', {}, gr.update(value='自动识别'),
                None, None, '—', '—', '—', '上传图片后开始检测。', note)
    except Exception as exc:
        return (None, '', {}, gr.update(value='自动识别'),
                None, None, '—', '—', '—', '无法预览所上传的图片。', f'原图读取失败：{exc}')


def _cache_lookup(filepath: str, selected: str, cache: dict | None):
    """Reuse actual prior automatic inspection only for the exact same image/category."""
    if not isinstance(cache, dict) or not isinstance(cache.get('record'), dict):
        return None
    if cache.get('sha256') != _fingerprint(filepath):
        return None
    record = cache['record']
    requested = '' if selected in ('', '自动识别', None) else str(selected).strip()
    if requested and requested != str(record.get('category') or ''):
        return None
    if not record.get('success'):
        return None
    return record


def recognize_image(filepath, access_code, cached):
    """Infer THIS uploaded photo's category via MCP inspect(category='')."""
    if not filepath:
        return '请先上传图片', gr.update(), cached or {}, '请先上传图片，然后识别类别。'
    try:
        _check_access(access_code)
        rec = _cache_lookup(filepath, '', cached)
        if rec is None:
            rec = inspect_image(str(filepath), '', valid_case_id(''))
        if not rec.get('success'):
            reason = str(rec.get('reason') or 'unknown')
            return '未识别到支持的类别', gr.update(), {}, f'无法识别当前图片：{reason}'
        name = str(rec.get('category') or '').strip()
        if not name:
            return '未返回产品类别', gr.update(), {}, '检测接口未返回 category，无法确认产品类别。'
        next_cache = {'sha256': _fingerprint(filepath), 'record': rec}
        return name, gr.update(value=name), next_cache, f'已识别当前图片的产品类别：**{name}**'
    except Exception as exc:
        return '识别失败', gr.update(), {}, f'类别识别失败：{exc}'


def _display_report(report: str) -> str:
    # Report is supplied by the real workflow. The UI has dedicated heatmap/mask cards.
    # Avoid duplicate embedded image links; preserve the original text and evidence list.
    output = re.sub(r'!\[[^\]]*\]\(https?://[^\s)]*\)', '', report or '')
    return output.strip() or '仲裁接口未返回可显示的中文裁定报告。'


def run_detection(filepath, category, access_code, cache, progress=gr.Progress()):
    """Yield image evidence first; then update with actual AgentArts response."""
    blank = (None, None, '—', '—', '—', '请上传图片后开始检测。', '等待检测。', cache or {}, '')
    if not filepath:
        yield (*blank[:5], '请先上传待检测工业图片。', '未上传图片。', *blank[7:])
        return
    try:
        _check_access(access_code)
    except IntegrationError as exc:
        yield (*blank[:5], str(exc), str(exc), *blank[7:])
        return

    selected = '' if category in ('自动识别', '', None) else str(category).strip()
    progress(0.05, desc='检测工业图片')
    record = None
    try:
        record = _cache_lookup(filepath, selected, cache)
        if record is None:
            record = inspect_image(str(filepath), selected, valid_case_id(''))
        else:
            progress(0.28, desc='复用当前图片的实际检测结果')
    except Exception as exc:
        yield (None, None, '—', '—', '检测失败',
               '### 图像检测暂不可用\n\n' + str(exc), 'AnomalyDINO MCP 调用失败。', {}, '')
        return

    summary = inspect_summary(record)
    category_name = str(summary.get('category') or '—')
    score = f'{summary["score"]:.4f}' if summary.get('score') is not None else '—'
    heatmap = fetch_remote_image(str(record.get('heatmap_url') or ''))
    mask = fetch_remote_image(str(record.get('mask_url') or ''))
    state = {'sha256': _fingerprint(filepath), 'record': record} if summary['success'] else {}
    name_field = category_name if summary['success'] else ''
    if not summary['success']:
        reason = str(summary.get('reason') or 'unknown')
        yield (heatmap, mask, category_name, score, '无法判定',
               f'### 当前图片无法检测\n\n检测服务返回：`{reason}`。',
               '类别可能未建参考库，建议人工复检。', {}, name_field)
        return

    visual_note = ''
    if record.get('heatmap_url') and heatmap is None:
        visual_note = '热力图已生成，但当前网页无法读取图片地址。'
    if record.get('mask_url') and mask is None:
        visual_note += ' 异常掩码暂时无法读取。'
    label = '检测到异常' if summary['is_anomaly'] else '未判为异常'
    status = '图像检测已完成。' + (' ' + visual_note if visual_note else '')
    progress(0.50, desc='生成检测结论')

    if (not summary['is_anomaly'] and summary['score'] is not None
            and summary['score'] < 0.4):
        report = (f'### 检测正常\n\n异常分数：**{score}**。'
                  '检测结果低于正常快速分流阈值 0.4，本次无需进入完整仲裁。')
        yield (heatmap, mask, category_name, score, '检测正常', report,
               status, state, name_field)
        return

    yield (heatmap, mask, category_name, score, label,
           '### 正在生成仲裁报告\n\n已完成图像检测，正在进行知识取证、工况反证与证据仲裁。',
           status, state, name_field)
    progress(0.68, desc='调用华为云 AgentArts 仲裁工作流')
    try:
        case_id = str(record.get('case_id') or '')
        result = call_agentarts(record, '', case_id)
    except Exception as exc:
        yield (heatmap, mask, category_name, score, '仲裁未完成',
               f'### 图像检测已完成，仲裁暂不可用\n\n{exc}',
               status + ' AgentArts 仲裁接口调用失败。', state, name_field)
        return

    verdict = VALID_VERDICT_LABELS.get(result.get('verdict'), '仲裁报告已返回')
    confidence = result.get('confidence')
    if confidence is not None:
        verdict += f' · {confidence:.0%}'
    report = _display_report(result.get('report') or '')
    progress(1, desc='完成')
    yield (heatmap, mask, category_name, score, verdict, report,
           status + ' 仲裁报告已返回。', state, name_field)


def build_app():
    with gr.Blocks(title='Industrial Evidence Agent | 工业异常检测与证据仲裁') as page:
        gr.HTML(HEADER)
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=330, elem_id='main-input'):
                gr.Markdown('### 01 / 上传与识别')
                image = gr.Image(label='待检测工业图片', type='filepath', sources=['upload'],
                                 height=300)
                category = gr.Dropdown(label='检测产品类别', choices=['自动识别'],
                                       value='自动识别', allow_custom_value=True,
                                       info='可保持自动识别，也可填写已建库的英文类别。')
                with gr.Row(equal_height=True):
                    recognize = gr.Button('识别图片类别', variant='secondary', scale=1)
                    recognized = gr.Textbox(label='识别结果', placeholder='点击左侧按钮识别',
                                            interactive=False, scale=1)
                access_code = gr.Textbox(label='访问口令', type='password',
                                         visible=bool(os.getenv('DEMO_ACCESS_CODE')))
                start = gr.Button('开始异常检测与证据仲裁', variant='primary', elem_id='detect-btn')
                gr.Markdown('选择图片后可直接检测，也可以先单独识别产品类别。', elem_id='small-note')
            with gr.Column(scale=7, min_width=430, elem_id='main-report'):
                gr.Markdown('### 02 / 检测结果与仲裁报告')
                with gr.Row():
                    detected = gr.Textbox(label='产品类别', value='—', interactive=False)
                    score = gr.Textbox(label='异常分数', value='—', interactive=False)
                    verdict = gr.Textbox(label='最终结论', value='—', interactive=False)
                report = gr.Markdown('上传图片并点击开始检测后，报告将在这里显示。',
                                     elem_id='report-content')
                status = gr.Markdown('等待检测。', elem_id='small-note')

        gr.Markdown('### 03 / 图像可视化')
        with gr.Row(elem_id='visual-evidence'):
            original = gr.HTML(value=image_preview_html(None), elem_id='original-image')
            heatmap = gr.Image(label='异常热力图', interactive=False, height=260)
            mask = gr.Image(label='异常掩码', interactive=False, height=260)

        current_cache = gr.State({})
        image.change(
            fn=reset_on_image_change, inputs=[image],
            outputs=[original, recognized, current_cache, category,
                     heatmap, mask, detected, score, verdict, report, status],
            queue=False,
        )
        recognize.click(
            fn=recognize_image, inputs=[image, access_code, current_cache],
            outputs=[recognized, category, current_cache, status],
        )
        start.click(
            fn=run_detection, inputs=[image, category, access_code, current_cache],
            outputs=[heatmap, mask, detected, score, verdict, report, status,
                     current_cache, recognized],
        )
    page.queue(default_concurrency_limit=1, max_size=12)
    return page


demo = build_app()

if __name__ == '__main__':
    demo.launch(server_name='0.0.0.0',
                server_port=int(os.getenv('PORT', os.getenv('GRADIO_SERVER_PORT', '7860'))),
                ssr_mode=False,
                theme=gr.themes.Soft(primary_hue='teal', neutral_hue='slate'),
                css=STYLE)
