#!/usr/bin/env python3
"""Validate verified binned loss evidence and render loss charts as SVG, no fabrication."""
import argparse
import hashlib
import html
import json
import math
from pathlib import Path

EXPECTED_CELLS = {
    'lg_head__frozen','lg_head__unfrozen','lg_self1__frozen','lg_self1__unfrozen',
    'lg_pair1__frozen','lg_pair1__unfrozen','lg_pair2__frozen','lg_pair2__unfrozen',
    'lg_pair6__frozen','lg_pair6__unfrozen','tiny_corr__unfrozen',
    'tiny_coarse__frozen','tiny_coarse__unfrozen','tiny_full__frozen','tiny_full__unfrozen',
}
SOURCE_LOG_SHA256 = '298bad49840d7ba81474372330ca4108029d6ffc2fa749c4a5a9ac9ff01dd16d'
PALETTE = ('#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4')


def load_and_validate(path):
    path = Path(path)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    payload = json.loads(raw)
    if payload.get('sha256') != SOURCE_LOG_SHA256:
        raise ValueError('Declared source training.jsonl SHA-256 differs from verified identity')
    if payload.get('rows') != 9477 or payload.get('first_batch_index') != 90523 \
            or payload.get('last_batch_index') != 99999 or payload.get('parse_errors') != 0 \
            or payload.get('bin_width') != 100:
        raise ValueError('Loss evidence run extent/parse/bin metadata mismatch')
    if payload.get('counts') != {cell: 9477 for cell in sorted(EXPECTED_CELLS)}:
        raise ValueError('Expected exactly 9477 real loss observations for all 15 trainable cells')
    bins = payload.get('bins')
    expected_starts = list(range(90500, 100000, 100))
    if not isinstance(bins, list) or [row.get('start') for row in bins] != expected_starts:
        raise ValueError('Expected complete sequence of 95 contiguous 100-index bins')
    series = {cell: [] for cell in EXPECTED_CELLS}
    for b in bins:
        losses = b.get('loss')
        if not isinstance(losses, dict) or set(losses) != EXPECTED_CELLS:
            raise ValueError(f"Bin {b.get('start')} must contain all 15 trainable cells only")
        for cell, pair in losses.items():
            if (not isinstance(pair, list) or len(pair) != 2
                    or not isinstance(pair[0], (int,float)) or not math.isfinite(pair[0])
                    or type(pair[1]) is not int or pair[1] <= 0):
                raise ValueError(f'Invalid loss/count record in bin {b["start"]}, cell {cell}')
            expected_count = 77 if b['start'] == 90500 else 100
            if pair[1] != expected_count:
                raise ValueError(f'Wrong bin count at {b["start"]}/{cell}')
            series[cell].append((b['start'] + pair[1] / 2, float(pair[0])))
    observed = sum(pair[1] for row in bins for pair in row['loss'].values())
    if observed != 9477 * len(EXPECTED_CELLS):
        raise ValueError('Binned observation total does not match row/cell evidence')
    return payload, series, {'evidence_file_sha256': digest,
        'source_training_log_sha256': SOURCE_LOG_SHA256, 'rows': payload['rows'],
        'first_batch_index': payload['first_batch_index'], 'last_batch_index': payload['last_batch_index'],
        'bin_count': len(bins), 'observation_count_per_cell': 9477,
        'cell_count': len(EXPECTED_CELLS), 'static_control_loss': None}


def render_plot(series, output, cells, title):
    width, height = 1100, 620
    left, right, top, bottom = 90, 280, 80, 90
    plot_w, plot_h = width-left-right, height-top-bottom
    points = [(x,y) for cell in cells for x,y in series[cell]]
    xmin, xmax = 90500, 100000
    ymin = math.floor(min(y for _,y in points)*10)/10
    ymax = math.ceil(max(y for _,y in points)*10)/10
    if ymax <= ymin: ymax = ymin + 1
    def tx(x): return left + (x-xmin)/(xmax-xmin)*plot_w
    def ty(y): return top + (ymax-y)/(ymax-ymin)*plot_h
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="#fcfcfb"/>',
             f'<text x="{width/2}" y="34" text-anchor="middle" font-family="system-ui, sans-serif" font-size="20" fill="#0b0b0b">{html.escape(title)}</text>']
    for i in range(6):
        yv=ymin+(ymax-ymin)*i/5; py=ty(yv)
        parts.append(f'<line x1="{left}" y1="{py:.2f}" x2="{left+plot_w}" y2="{py:.2f}" stroke="#e1e0d9"/>')
        parts.append(f'<text x="{left-12}" y="{py+4:.2f}" text-anchor="end" font-family="system-ui, sans-serif" font-size="12" fill="#52514e">{yv:.1f}</text>')
    for xv in range(90500,100001,1000):
        px=tx(xv); parts.append(f'<line x1="{px:.2f}" y1="{top}" x2="{px:.2f}" y2="{top+plot_h}" stroke="#f0efec"/>')
        parts.append(f'<text x="{px:.2f}" y="{top+plot_h+24}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="11" fill="#52514e">{xv}</text>')
    parts += [f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="#c3c2b7"/>',
              f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#c3c2b7"/>',
              f'<text x="{left+plot_w/2}" y="{height-22}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="14" fill="#52514e">Global batch index (bin means; continuation only)</text>',
              f'<text x="22" y="{top+plot_h/2}" transform="rotate(-90 22 {top+plot_h/2})" text-anchor="middle" font-family="system-ui, sans-serif" font-size="14" fill="#52514e">Mean training loss</text>']
    for index,cell in enumerate(cells):
        color=PALETTE[index % len(PALETTE)]
        poly=' '.join(f'{tx(x):.2f},{ty(y):.2f}' for x,y in series[cell])
        parts.append(f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>')
        ly=top+18+index*23
        parts.append(f'<line x1="{left+plot_w+22}" y1="{ly-4}" x2="{left+plot_w+46}" y2="{ly-4}" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<text x="{left+plot_w+54}" y="{ly}" font-family="system-ui, sans-serif" font-size="11" fill="#52514e">{html.escape(cell)}</text>')
    parts.append('</svg>')
    Path(output).write_text('\n'.join(parts)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence_json'); parser.add_argument('--output-dir',required=True)
    args=parser.parse_args(); payload,series,report=load_and_validate(args.evidence_json)
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    render_plot(series,out/'v58_100k_loss_lg.svg',sorted(c for c in EXPECTED_CELLS if c.startswith('lg_')),
                'v58 100k continuation loss — LightGlue family')
    render_plot(series,out/'v58_100k_loss_tiny.svg',sorted(c for c in EXPECTED_CELLS if c.startswith('tiny_')),
                'v58 100k continuation loss — Tiny family')
    report.update(run_id='g2l-v58-target100k-a3bc66ea93c9',continuation_start=90523,
        continuation_end_exclusive=100000,bins_are_means=True,static_control='tiny_corr__frozen',
        static_control_has_no_loss=True,note='Continuation from 90523 only; not earlier training history.')
    (out/'v58_100k_loss_validation.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
    print(json.dumps(report,sort_keys=True,indent=2))

if __name__=='__main__': main()
