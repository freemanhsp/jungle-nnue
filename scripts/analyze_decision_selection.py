"""Export lightweight evidence/curves from the closed batch; no model execution."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.data.development import sha256_file
from jungle_nnue.transfer_plan import create

root=Path(__file__).resolve().parents[1];base=root/'artifacts/runs/decision-selection/v1';out=root/'docs/experiments/decision-selection'
files={'selection':base/'training/result.json','selection_verification':base/'training/verification.json',
       'diagnosis':base/'diagnosis-retry3/result.json','teacher_stability':base/'teacher-stability/result.json',
       'train_pairs':base/'train-pair-stability/result.json','rank':base/'rank-training/result.json',
       'rank_verification':base/'rank-training/verification.json','leaves':base/'leaf-audit/result.json'}
reports={k:json.loads(p.read_text()) for k,p in files.items()}
if not all(reports[k]['passed'] for k in ('selection_verification','rank_verification','teacher_stability','train_pairs')):
    raise ValueError('closed batch verification missing')
for training,verification in [('selection','selection_verification'),('rank','rank_verification')]:
    if reports[verification]['result_sha256']!=sha256_file(files[training]):raise ValueError('training verification association differs')
if reports['selection']['gate']['passed'] or reports['rank']['gate']['passed']:
    raise ValueError('this closed negative-batch exporter requires the observed failed gates')
if any((base/p).exists() for p in ('confirmation','matches','dataset')):
    raise ValueError('unexpected fresh evaluation branch')
checked_commits={}
for name,r in reports.items():
    if 'code_sha256' not in r:continue
    if r['git_dirty']:raise ValueError('run used dirty code')
    revision=r['git_head']
    if revision not in checked_commits:
        checked_commits[revision]=0
        for path,expected in r['code_sha256'].items():
            payload=subprocess.check_output(['git','show',revision+':'+path],cwd=root)
            if hashlib.sha256(payload).hexdigest()!=expected:raise ValueError('recorded run code does not match its commit')
            checked_commits[revision]+=1

curves=[];models=[];table=[]
for name,report in [('CE',reports['selection']),('CE+rank',reports['rank'])]:
    for trial in report['trials']:
        if name=='CE' and trial['condition']=='C-P':continue
        path=root/trial['path'];curve=json.loads((path.parent/'curve.json').read_text())
        for c in curve:
            curves.append({'condition':name,'seed':trial['seed'],'epoch':c['epoch'],'optimizer_steps':c['step'],
                           'samples_seen':c['samples_seen'],'selected':int(c['epoch']==trial['selected_epoch']),
                           'train_kl':c['train']['metrics']['teacher_kl'],'dev_kl':c['dev']['metrics']['teacher_kl'],
                           'train_regret':c['train']['same_inventory_decisions']['teacher_utility_regret'],
                           'dev_regret':c['dev']['same_inventory_decisions']['teacher_utility_regret'],
                           'natural_dev_regret':c['dev']['natural_same_inventory']['teacher_utility_regret'],
                           'dev_pair_accuracy':c['dev']['pairwise']['accuracy']})
        models.append({k:trial[k] for k in ('condition','seed','selected_epoch','selected_step','path','sha256','checkpoint_path','checkpoint_sha256','protocol_sha256')})
        table.append({'condition':name,'seed':trial['seed'],'epoch':trial['selected_epoch'],
                      'train_kl':trial['train']['metrics']['teacher_kl'],'dev_kl':trial['dev']['metrics']['teacher_kl'],
                      'dev_regret':trial['dev']['same_inventory_decisions']['teacher_utility_regret'],
                      'natural_dev_regret':trial['dev']['natural_same_inventory']['teacher_utility_regret'],
                      'dev_pair_accuracy':trial['dev']['pairwise']['accuracy']})
summaries={}
for name in ('CE','CE+rank'):
    rs=[r for r in table if r['condition']==name]
    summaries[name]={k:sum(r[k] for r in rs)/len(rs) for k in ('train_kl','dev_kl','dev_regret','natural_dev_regret','dev_pair_accuracy')}
raw_teacher_seconds=0.;transport_files={};successful=failed=attempted=0;file_intervals=[]
for dirname in ('diagnosis','diagnosis-retry1','diagnosis-retry2','diagnosis-retry3','teacher-stability','train-pair-stability'):
    folder=base/dirname/'teacher'
    for p in folder.iterdir():
        if p.is_file():transport_files[p.relative_to(root).as_posix()]=sha256_file(p)
    attempted+=len((folder/'requests.jsonl').read_text().splitlines())
    for row in map(json.loads,(folder/'responses.jsonl').read_text().splitlines()):
        if row.get('status')=='ok':
            successful+=1;raw_teacher_seconds+=row.get('neural_seconds',0)+sum(s['seconds'] for s in row['search_stages'])
        else:failed+=1
    ps=[p for p in folder.iterdir() if p.is_file()]
    if all(hasattr(p.stat(),'st_birthtime') for p in ps):
        file_intervals.append({'folder':folder.relative_to(root).as_posix(),
                              'seconds':max(p.stat().st_mtime for p in ps)-min(p.stat().st_birthtime for p in ps),
                              'clock':'filesystem creation/modification; approximate process-active interval, not scientific benchmark'})
diagnosis=reports['diagnosis'];loss_cases=[r for r in diagnosis['cases'] if r['kind']=='loss']
summary={'record_date':'2026-12-02','schema':'jungle-decision-selection-analysis-v1',
         'sources':{k:{'path':p.relative_to(root).as_posix(),'sha256':sha256_file(p)} for k,p in files.items()},
         'verified_run_commits':checked_commits,'selection_gate':reports['selection']['gate'],'rank_gate':reports['rank']['gate'],
         'selected_metrics':table,'means':summaries,
         'diagnosis':{'cases':len(diagnosis['cases']),'loss_cases':len(loss_cases),'loss_games':7,
                      'avoidable_four_ply_loss_cases':sum(r['avoidable_four_ply_loss'] for r in loss_cases),
                      'already_forced_four_ply_loss_cases':sum(r['all_moves_four_ply_loss'] for r in loss_cases),
                      'teacher_informative_parents':sum(max(r['utilities64'].values())-min(r['utilities64'].values())>=.05 for r in diagnosis['teacher_comparisons']),
                      'teacher_parents':len(diagnosis['teacher_comparisons']),'PV_prefix_completions':diagnosis['PV_prefix_completions'],
                      'maximum_root_score_error':diagnosis['maximum_score_error']},
         'teacher_stability':{k:reports['teacher_stability'][k] for k in ('checked_parent_groups','checked_pairs','stable_pairs','stable_fraction')},
         'TRAIN_pair_stability':{k:reports['train_pairs'][k] for k in ('selected','retained','teacher_calls')},
         'leaves':{k:reports['leaves'][k] for k in ('summary','nonterminal_leaves','terminal_leaves_excluded','leaves_with_unseen_piece_square','proof_states')},
         'resources':{'new_artifact_bytes':sum(p.stat().st_size for p in base.rglob('*') if p.is_file()),
                      'optimization_steps':reports['selection']['optimization_steps']+sum(t['steps'] for t in reports['rank']['trials']),
                      'optimization_seconds':reports['selection']['elapsed_seconds']+reports['rank']['elapsed_seconds'],
                      'verified_probability_vectors':reports['selection_verification']['saved_probability_vectors']+reports['rank_verification']['saved_probability_vectors'],
                      'teacher_successful_responses':successful,'teacher_error_responses':failed,'teacher_requests':attempted,
                      'saved_teacher_neural_search_seconds':raw_teacher_seconds,'teacher_file_intervals':file_intervals},
         'teacher_transport_sha256':transport_files,'fresh_confirmation_opened':False,'new_matches_played':False,
         'model_selection_repeated_by_analysis':False}
create(out/'analysis-results.json',summary)
create(out/'frozen-models.json',{'schema':'jungle-decision-selection-freeze-v1','record_date':'2026-12-02',
                               'confirmation_opened':False,'promoted_candidate':None,'models':models,'reason':'both development gates failed; no fresh evaluation'})
with (out/'learning-curves.csv').open('x',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(curves[0]));writer.writeheader();writer.writerows(curves)
template=(root/'docs/experiments/f1-data-scale/learning-curves.html').read_text()
template=template.replace('F1数据规模学习曲线','F1选点与排序辅助学习曲线')
begin=template.index('<script>const data=');end=template.index(";const colors=",begin)
points=[{**c,'level':'A' if c['condition']=='CE' else 'B','rows':5750} for c in curves]
template=template[:begin]+'<script>const data='+json.dumps(points,separators=(',',':'))+template[end:]
template=template.replace("['A','B','C']","['A','B']")
template=template.replace('<option value="train_kl">训练集KL</option>',
                          '<option value="train_kl">训练集KL</option><option value="dev_regret">开发同子力regret</option><option value="natural_dev_regret">自然/均匀子集regret</option><option value="dev_pair_accuracy">可靠对排序准确率</option>')
template=template.replace('共同完整epoch、固定F1-H64；每行暴露次数相同，总计算量随规模增加。曲线来自保存的训练/开发指标，确认集只评价冻结选点。',
                          '固定5750行、F1-H64与共同CE曝光。蓝色为CE（P=R），橙色为CE＋32个稳定候选对辅助项；两种子路线均未通过开发门，没有启动新确认或比赛。')
template=template.replace('A蓝色，B橙色，C绿色；图例同时显示有效训练行数。','蓝色CE，橙色CE＋rank；图例同时显示有效训练行数。')
template=template.replace("l.level+' ('+count+'行)'","(l.level==='A'?'CE':'CE+rank')+' ('+count+'行)'")
with (out/'learning-curves.html').open('x') as stream:stream.write(template)
print(json.dumps({'means':summaries,'resources':summary['resources'],'diagnosis':summary['diagnosis']},ensure_ascii=False,indent=2))
