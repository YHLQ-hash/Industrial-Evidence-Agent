"""Hugging Face Gradio front end for user's real AnomalyDINO + AgentArts agent."""
from __future__ import annotations

import json
import os
from pathlib import Path

import gradio as gr

from services import (
    AGENTARTS_API_URL, MCP_URL, IntegrationError, call_agentarts,
    fetch_remote_image, inspect_image, inspect_summary, list_categories, valid_case_id,
)

THEME_CSS = """
.gradio-container {max-width: 1420px !important; margin: auto !important;}
#masthead {background: linear-gradient(112deg,#101f37,#18364b); padding:27px 30px;
    border-radius:14px; color:white; margin: 6px 0 19px 0;}
#masthead h1 {color:white !important;font-size:27px;margin:0 0 8px 0;line-height:1.25;}
#masthead p {color:#c0d2de;margin:0;font-size:14px;line-height:1.75;}
#masthead .tag {font-size:12px;color:#bdeade;border:1px solid #3a7180;display:inline-block;
    border-radius:100px;padding:4px 11px;margin-bottom:11px;letter-spacing:.07em;}
#verdict-panel {border:1px solid var(--border-color-primary);border-radius:12px;padding:15px 18px;}
#step-hint {font-size:12px;color:var(--body-text-color-subdued);margin:7px 0 12px;}
#run-btn {font-weight:700;}
#photo-triptych img {object-fit:contain !important;}
footer {display:none !important;}
"""

BANNER = '''<div id="masthead">
  <div class="tag">AGENTARTS  ·  INDUSTRIAL QUALITY INTELLIGENCE</div>
  <h1>Industrial Evidence Agent <span style="font-weight:400;color:#add6d8">| 工业异常证据仲裁</span></h1>
  <p>AnomalyDINO 视觉检测 · 工业知识库取证 · 成像工况反证 · 三态证据仲裁<br>
  面向工业质量检测的可解释辅助分析系统。检测结果与仲裁结论均来自实际接口，不使用模拟输出。</p>
</div>'''


def refresh_categories():
    try:
        names, raw = list_categories()
        choices = ['自动识别'] + names
        if not names:
            return gr.update(choices=choices, value='自动识别'), 'MCP 已响应，但未识别到类别列表结构，请查看原始响应。', raw
        return gr.update(choices=choices, value='自动识别'), f'已从 AnomalyDINO MCP 读取 **{len(names)}** 个类别。', raw
    except Exception as exc:
        return gr.update(), f'类别读取失败：{exc}', {'error': str(exc)}


def process(image_path, category, case_id, desc, access_code, use_arbitration, progress=gr.Progress()):
    """Yield the actual detection first, then update it with real AgentArts verdict."""
    empty = (None, None, '—', '—', '—', '', {}, {}, '')
    if not image_path:
        yield (*empty[:5], '请先上传待检测图片。', *empty[6:])
        return
    required_code = os.getenv('DEMO_ACCESS_CODE', '')
    if required_code and access_code != required_code:
        yield (*empty[:5], '访问口令不正确，未调用任何外部服务。', *empty[6:])
        return
    try:
        case = valid_case_id(case_id)
    except IntegrationError as exc:
        yield (*empty[:5], str(exc), *empty[6:])
        return

    selected_cat = '' if category in (None, '', '自动识别') else str(category)
    progress(0.05, desc='准备图片与 MCP 请求')
    try:
        rec = inspect_image(str(image_path), selected_cat, case)
    except Exception as exc:
        yield (None, None, '检测服务异常', '—', '—', '', {}, {'mcp_error': str(exc)},
               f'AnomalyDINO MCP 调用失败：{exc}')
        return

    summary = inspect_summary(rec)
    heatmap = fetch_remote_image(str(rec.get('heatmap_url') or ''))
    mask = fetch_remote_image(str(rec.get('mask_url') or ''))
    score_str = f'{summary["score"]:.4f}' if summary['score'] is not None else '—'
    threshold_str = str(summary['threshold']) if summary['threshold'] is not None else '—'
    label = '异常响应' if summary['is_anomaly'] else '未判为异常'
    if not summary['success']:
        label = '检测失败 / 域外'
    progress(0.48, desc='检测结果已返回')
    status = (f'**图像检测完成** · case_id: `{case}` · 结果：{label} · '
              f'类别：`{summary["category"]}` · 异常阈值：{threshold_str}')
    if rec.get('heatmap_url') and heatmap is None:
        status += '\n\n热力图 URL 已收到，但图片未能从 MCP 服务下载；可在「接口诊断」中查看 URL。'
    if rec.get('mask_url') and mask is None:
        status += '\n\n掩码 URL 已收到，但图片未能从 MCP 服务下载。'
    if not summary['success']:
        message = ('### 域外或检测失败\n\n'
                   f'检测服务返回：`{summary["reason"] or "unknown"}`。'
                   '当前类别没有有效检测记录，建议人工复核。')
        yield (heatmap, mask, summary['category'], score_str, label,
               message, rec, {'stage': 'detection', 'case_id': case}, status)
        return
    if summary['is_anomaly'] is False and summary['score'] is not None and summary['score'] < 0.4:
        message = ('### 检测正常（快速分流）\n\n'
                   f'异常分数 **{score_str}** 小于正常早退阈值 **0.4**，'
                   '并且检测服务返回 `is_anomaly=false`。按照参赛主工作流设计，本次不进入完整仲裁。'
                   '\n\n此结论仅供辅助质检使用。')
        yield (heatmap, mask, summary['category'], score_str, '检测正常',
               message, rec, {'stage': 'normal_short_circuit', 'case_id': case}, status)
        return

    # First expose real detection, then run the separate arbitration service.
    interim = '### 正在获取仲裁结果\n\n已获得真实检测记录与可视化证据，正在向 AgentArts 发送案卷。'
    yield (heatmap, mask, summary['category'], score_str, label,
           interim, rec, {'stage': 'detection_complete', 'case_id': case}, status)
    if not use_arbitration:
        yield (heatmap, mask, summary['category'], score_str, '仅检测',
               '### 仅展示检测结果\n\n已按选择跳过 AgentArts 仲裁，不会伪造三态结论。',
               rec, {'stage': 'arbitration_disabled', 'case_id': case}, status)
        return
    progress(0.65, desc='正在调用 AgentArts 取证、反证与仲裁')
    try:
        result = call_agentarts(rec, desc or '', case)
    except Exception as exc:
        message = ('### 检测已完成，仲裁暂不可用\n\n'
                   f'AgentArts API 调用未成功：`{str(exc)}`\n\n'
                   '以上异常分数、热力图与掩码仍为真实 MCP 检测结果。')
        yield (heatmap, mask, summary['category'], score_str, '仲裁未完成',
               message, rec, {'stage': 'arbitration_failed', 'error': str(exc), 'case_id': case}, status)
        return
    label_map = {
        'confirm_alarm': '确认报警',
        'false_positive': '判定误报',
        'downgrade_watch': '降级观察',
    }
    verdict = label_map.get(result['verdict'], '已返回裁定报告')
    if result.get('confidence') is not None:
        verdict += f' · 置信度 {result["confidence"]:.0%}'
    diagnostic = {
        'stage': 'arbitration_complete',
        'case_id': case,
        'mcp_heatmap_url': rec.get('heatmap_url', ''),
        'mcp_mask_url': rec.get('mask_url', ''),
        'arbitration': result,
    }
    progress(1, desc='检测与仲裁完成')
    yield (heatmap, mask, summary['category'], score_str, verdict,
           result['report'], rec, diagnostic, status + '\n\n**AgentArts 仲裁接口已返回报告。**')


def create_demo():
    theme = gr.themes.Soft(primary_hue='teal', neutral_hue='slate')
    with gr.Blocks(title='Industrial Evidence Agent | 工业异常证据仲裁') as demo:
        gr.HTML(BANNER)
        gr.Markdown('**工作路径**　上传图像 → AnomalyDINO MCP → 检测证据 → AgentArts 取证 / 反证 → 仲裁报告', elem_id='step-hint')
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=340):
                gr.Markdown('### 01 · 检测输入')
                image = gr.Image(label='待检测工业图像', type='filepath', sources=['upload'], height=310)
                with gr.Row():
                    category = gr.Dropdown(label='产品类别', choices=['自动识别'], value='自动识别',
                                           allow_custom_value=True, interactive=True, scale=3,
                                           info='类别请从 MCP 动态读取；留空等价于自动判类')
                    refresh = gr.Button('读取类别', variant='secondary', scale=1)
                case_id = gr.Textbox(label='案件编号（可选）', placeholder='留空将自动生成 CASE-...', max_lines=1)
                desc = gr.Textbox(label='异常现象补充描述（可选）', placeholder='例如：金属零件表面疑似存在细长划痕', lines=2)
                access_code = gr.Textbox(label='演示访问口令（仅当管理员设置时填写）', type='password',
                                         visible=bool(os.getenv('DEMO_ACCESS_CODE')))
                use_arbitration = gr.Checkbox(label='调用华为云 AgentArts 完整仲裁', value=True)
                run = gr.Button('开始检测与证据仲裁', variant='primary', elem_id='run-btn')
                gr.Markdown('检测图片会发送至外部 MCP；仲裁案卷会发送至华为云。请勿上传未经授权的敏感工业图片。')
            with gr.Column(scale=6, min_width=480):
                gr.Markdown('### 02 · 检测与仲裁结果')
                with gr.Row():
                    detected_category = gr.Textbox(label='识别类别', value='—', interactive=False)
                    score = gr.Textbox(label='异常分数', value='—', interactive=False)
                    verdict = gr.Textbox(label='裁定状态', value='—', interactive=False)
                with gr.Tabs():
                    with gr.Tab('裁定报告'):
                        report = gr.Markdown('上传工业图片后，真实检测结果和 AgentArts 报告将在这里显示。', elem_id='verdict-panel')
                    with gr.Tab('检测记录 JSON'):
                        detection_json = gr.JSON(label='AnomalyDINO 原始结构化检测结果', value={})
                    with gr.Tab('接口诊断与证据'):
                        diagnostic_json = gr.JSON(label='返回值 / 连接状态（无 API Key）', value={})
                status = gr.Markdown('等待检测。')
        gr.Markdown('### 03 · 视觉证据（保留 AnomalyDINO 输出）')
        with gr.Row(elem_id='photo-triptych'):
            original = gr.Image(label='原始输入图像', interactive=False, height=260)
            heatmap = gr.Image(label='异常热力图', interactive=False, height=260)
            mask = gr.Image(label='异常掩码', interactive=False, height=260)
        gr.Markdown('**说明**：正常图可按主工作流规则快速结束；对于域外类别、MCP 故障或 AgentArts 故障，页面会显示实际故障，不生成虚构裁定。此系统用于辅助检测与证据分析。')
        with gr.Accordion('服务配置及文档', open=False):
            gr.Markdown('''- AnomalyDINO MCP：`https://maxianglin-anomalydino-mcp.hf.space/gradio_api/mcp/`
- AgentArts：通过服务器环境变量 `AGENTARTS_API_URL` 与 Secret `AGENTARTS_API_KEY` 调用。
- 采用你导出的报警仲裁工作流契约：`detection_record`（JSON 字符串）、`condition`（Object）、`case_id`、`shape_type`、`defect_desc`、`query`。
- 产品类别不会写死。点击「读取类别」实时调用 MCP 的 `list_categories`。
- 本网页与原 AnomalyDINO 服务器分离，不改动原服务器模型和检测逻辑。''')
            categories_status = gr.Markdown('尚未请求类别列表。')
            categories_raw = gr.JSON(label='类别接口原始返回', value={})
        refresh.click(fn=refresh_categories, outputs=[category, categories_status, categories_raw])
        image.change(fn=lambda x: x, inputs=[image], outputs=[original], queue=False)
        run.click(fn=process, inputs=[image, category, case_id, desc, access_code, use_arbitration],
                  outputs=[heatmap, mask, detected_category, score, verdict,
                           report, detection_json, diagnostic_json, status])
    demo.queue(default_concurrency_limit=1, max_size=12)
    return demo


demo = create_demo()

if __name__ == '__main__':
    demo.launch(server_name='0.0.0.0', server_port=int(os.environ.get('PORT', os.environ.get('GRADIO_SERVER_PORT', '7860'))), theme=gr.themes.Soft(primary_hue='teal', neutral_hue='slate'), css=THEME_CSS)
