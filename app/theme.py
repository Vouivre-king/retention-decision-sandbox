"""看板样式：颜色常量与 KPI 卡片 HTML（UI 英文，注释中文）。"""


def kpi_card(label, value, unit="", note=""):
    """返回一张 KPI 卡片的 HTML，value 已由数据层实时计算后传入。"""
    unit_html = f'<span style="font-size:0.9em;color:#5a6b7b;"> {unit}</span>' if unit else ""
    note_html = f'<div style="font-size:0.78em;color:#7a8896;margin-top:4px;">{note}</div>' if note else ""
    return (
        '<div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;'
        'padding:14px 16px;box-shadow:0 1px 3px rgba(15,23,42,0.06);">'
        f'<div style="font-size:0.8em;color:#64748b;letter-spacing:0.02em;">{label}</div>'
        f'<div style="font-size:1.9em;font-weight:700;color:#1e3a5f;margin-top:6px;">'
        f'{value}{unit_html}</div>{note_html}</div>'
    )


def what_so_what(what, so_what):
    """每张图下面一行 What / So What，不超过两句（调用方控制长度）。"""
    return (
        f'<div style="font-size:0.85em;color:#475569;margin:6px 0 18px 0;'
        f'padding-left:10px;border-left:3px solid #94a3b8;">'
        f'<b>What</b>: {what} &nbsp; <b>So What</b>: {so_what}</div>'
    )


COLORS = {
    "primary": "#1e3a5f",
    "active": "#2e6f9e",
    "external": "#d98b3a",
    "baseline": "#94a3b8",
    "warn": "#b45309",
}
