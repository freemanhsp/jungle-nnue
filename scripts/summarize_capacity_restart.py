"""Prepare lightweight evidence from verified saved results; no inference."""
import csv
import hashlib
import json
from pathlib import Path
import statistics


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compact(value):
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items() if k != 'per_component'}
    if isinstance(value, list):
        return [compact(v) for v in value]
    return value


def main():
    root = Path.cwd(); run = root / 'artifacts/runs/capacity-restart/v1'
    report = json.loads((run / 'training/result.json').read_text())
    verification = json.loads((run / 'analysis/verification.json').read_text())
    if not verification['passed'] or verification['training_result_sha256'] != digest(run / 'training/result.json'):
        raise ValueError('verified training result changed')
    out = root / 'docs/experiments/capacity-restart'
    def write(name, value):
        (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + chr(10))
    write('training-evidence.json', {'record_date': '2026-12-04',
        'result_path': (run / 'training/result.json').relative_to(root).as_posix(),
        'result_sha256': digest(run / 'training/result.json'), **compact(report)})
    for name in ('verification.json', 'learning-curves.csv'):
        (out / name).write_bytes((run / 'analysis' / name).read_bytes())
    records = []
    for t in report['trials']:
        dev = t['scores']['dev']; natural = t['scores']['natural']['metrics']
        records.append({'condition': t['condition'], 'seed': t['seed'], 'parameters': t['parameters'],
            'step': t['selected_step'], 'reused': t['reused'], 'natural_kl': natural['teacher_kl'],
            'restart_kl': t['scores'].get('restart', {}).get('metrics', {}).get('teacher_kl'),
            'dev_kl': dev['metrics']['teacher_kl'], 'dev_mse': dev['metrics']['utility_mse'],
            'same_inventory_regret': dev['same_inventory_decisions']['teacher_utility_regret'],
            'same_inventory_top_choice': dev['same_inventory_decisions']['top_choice_accuracy'],
            'ordinary_kl': dev['strata']['O']['teacher_kl'], 'leaf_kl': dev['strata']['L']['teacher_kl']})
    with (out / 'selected-models.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    cfg = json.loads((root / 'configs/experiments/capacity-restart-v1.json').read_text())
    # Distinguish pool size, exposure and unique rows seen before early selection.
    from jungle_nnue.restart_training import sample_schedule
    from jungle_nnue.capacity_restart_training import exposure
    metadata = {}
    for domain in ('natural', 'r10000'):
        item = cfg['inputs'][domain]; source = root / item['path']
        if digest(source) != item['sha256']:
            raise ValueError('sampling source changed')
        metadata[domain] = []
        with source.open() as stream:
            for line in stream:
                row = json.loads(line)
                metadata[domain].append({k: row[k] for k in ('group_id', 'weight')})
    streams = {}; seen = []
    for t in report['trials']:
        key = (t['data_condition'], t['seed'])
        if key not in streams:
            streams[key] = sample_schedule(metadata['natural'], metadata['r10000'] if key[0] == 'R10' else None, key[1], 6144)
        schedule = streams[key]
        if exposure(schedule) != t['exposure']:
            raise ValueError('recomputed optimizer exposure differs')
        selected = tuple(x[:t['selected_step']] if x is not None else None for x in schedule)
        seen.append({'condition': t['condition'], 'seed': t['seed'], 'step': t['selected_step'],
                     'at_selected': exposure(selected), 'at_budget_end': exposure(schedule)})
    write('selected-exposure.json', {'record_date': '2026-12-04', 'trials': seen})
    contrasts = {}
    for a in cfg['architectures']:
        n = report['summary'][a + '-N']; r = report['summary'][a + '-R10']
        contrasts[a] = {'kl_difference_R10_minus_N': r['dev']['teacher_kl'] - n['dev']['teacher_kl'],
            'kl_relative_reduction': 1 - r['dev']['teacher_kl'] / n['dev']['teacher_kl'],
            'regret_difference_R10_minus_N': r['same_inventory_decisions']['teacher_utility_regret'] - n['same_inventory_decisions']['teacher_utility_regret'],
            'R10_dev_kl_range': [min(x['dev_kl'] for x in records if x['condition'] == a + '-R10'),
                                 max(x['dev_kl'] for x in records if x['condition'] == a + '-R10')]}
    write('contrasts.json', {'record_date': '2026-12-04', 'development_only': True, 'data_effects': contrasts})
    curves = {}
    for c in report['summary']:
        members = [t for t in report['trials'] if t['condition'] == c]
        raw = [json.loads((root / t['curve_path']).read_text()) for t in members]
        points = []
        for i, step in enumerate(cfg['checkpoints']):
            p = {'step': step, 'objective': statistics.mean(r[i]['train_objective_kl'] for r in raw)}
            for domain in raw[0][i]['scores']:
                p[domain] = statistics.mean(r[i]['scores'][domain]['metrics']['teacher_kl'] for r in raw)
            points.append(p)
        curves[c] = points
    write('mean-curves.json', curves)
    # Interactive exploration artifact; CSV remains the source for publication plots.
    template = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>容量与关系模型学习曲线</title>
<style>body{font:16px system-ui;max-width:1100px;margin:30px auto;padding:0 20px;color:#182433}select{font:inherit;padding:6px}svg{width:100%;background:#fbfcff;border:1px solid #ccd}text{font:13px system-ui}</style>
<h1>2026-12-04：新标签下的容量与关系模型</h1><p>三种子平均，旧dev只作开发选点。点击曲线上的点可查看数值。表内最终成绩是各种子各自最优点的均值，并非此平均曲线的最低点。</p>
<label>结构 <select id="model"><option>F1-H64</option><option>F1-H512</option><option>P-H128</option><option>PT-H128</option></select></label>
<label><input type="checkbox" id="log" checked>压缩更新次数横轴</label><p>蓝：N；红：R10。实线：dev；虚线：训练混合目标KL。R10训练目标为0.75自然＋0.25重启。</p><svg id="chart" viewBox="0 0 1000 540"></svg><p id="value">悬停查看数值；KL越低越好。</p>
<script>const curves=DATA;const svg=document.querySelector('#chart');function node(tag,a,t){const e=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const k in a)e.setAttribute(k,a[k]);if(t!==undefined)e.textContent=t;svg.append(e);return e}
function draw(){svg.innerHTML='';const name=document.querySelector('#model').value,log=document.querySelector('#log').checked;const sets=['N','R10'].flatMap((c,i)=>['dev','objective'].map(d=>({name:c,domain:d,color:['#1769aa','#c63c42'][i],points:curves[name+'-'+c]})));const ymax=Math.max(...sets.flatMap(s=>s.points.map(p=>p[s.domain])))*1.08;const X=x=>70+870*(log?Math.log1p(x)/Math.log1p(6144):x/6144),Y=y=>460-390*y/ymax;for(let i=0;i<=5;i++){let v=ymax*i/5;node('line',{x1:70,x2:940,y1:Y(v),y2:Y(v),stroke:'#dde2ea'});node('text',{x:60,y:Y(v)+4,'text-anchor':'end'},v.toFixed(2))}for(const x of [0,96,384,1536,6144])node('text',{x:X(x),y:487,'text-anchor':'middle'},x);node('text',{x:500,y:520,'text-anchor':'middle'},'优化更新次数');node('text',{x:20,y:32},'KL');for(const s of sets){node('polyline',{points:s.points.map(p=>X(p.step)+','+Y(p[s.domain])).join(' '),fill:'none',stroke:s.color,'stroke-width':2,'stroke-dasharray':s.domain==='dev'?'':'6 4'});for(const p of s.points){const text=s.name+' '+s.domain+' step '+p.step+': '+p[s.domain].toFixed(6);const c=node('circle',{cx:X(p.step),cy:Y(p[s.domain]),r:4,fill:s.color});const title=document.createElementNS('http://www.w3.org/2000/svg','title');title.textContent=text;c.append(title);c.addEventListener('click',()=>document.querySelector('#value').textContent=text)}}}for(const id of ['model','log'])document.querySelector('#'+id).addEventListener('change',draw);draw();</script></html>'''
    (out / 'learning-curves.html').write_text(template.replace('DATA', json.dumps(curves, allow_nan=False)))
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
